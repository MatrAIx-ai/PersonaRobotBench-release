"""Measured PhysX spread/wipe components, with fixed-tool G1 or Cartesian fixture.

No goal object/particle is commanded after reset. Tools receive robot joint
drive targets only. Cartesian mode is a material test, not humanoid readiness.
G1 mode uses an explicitly mounted tool, not an unmeasured free grasp.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
from components_spread_clean_metrics import SPREAD,CLEAN,spreading,cleaning,check_clean,stationary_pause,released_user_information,spread_clearance_sanity
# Spread clips by task group (clips/<n>/scene.json); any other clip (148) is the pan wipe on the jelly-derived scene.
SPREAD_GROUPS={117:'spread_almond_butter',118:'spread_jelly',198:'spread_almond_butter'}
# Initial dollop lattices (x, y, z counts at 3 mm spacing); every entry holds the same 3520 particles and 45 mL.
SPREAD_DOLLOPS={'narrow':(11,32,10),'compact':(16,20,11)}
# Centre-out sweeps: target -> (axis, direction). The blade lowers at the bread centre and pushes outward.
CENTRE_OUT_STROKES={'centre_to_right':(0,1),'centre_to_left':(0,-1),'centre_to_top':(1,1),'centre_to_bottom':(1,-1)}
# Centre-out sweeps toward the bread corners, listed in the scripted pinwheel order: target -> (x sign, y sign).
# The blade stays perpendicular to the sweep through a 45 degree yaw; the extent is per axis.
CENTRE_DIAGONAL_STROKES={'centre_to_top_right':(1,1),'centre_to_bottom_right':(1,-1),'centre_to_bottom_left':(-1,-1),'centre_to_top_left':(-1,1)}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blade_reach(pattern,extent_m,tool_length_m=.13,axis_extent_m=None):
    """Furthest bread-plane reach of a stroke's end pose per axis, from the bread centre, in metres.

    The blade is 15 mm wide. Axis strokes put its front face at extent+0.0075 along the sweep axis and its ends at half
    the blade length across it. Diagonal strokes yaw the blade 45 degrees, so the front face centre sits at
    extent+0.0075/sqrt(2) per axis and the leading corner a further half length/sqrt(2) along one axis.
    """
    extent,half=float(extent_m),float(tool_length_m)/2
    if pattern=='centre_diagonal':
        front=extent+.0075/2**.5
        corner=front+half/2**.5
    elif pattern=='centre_star':
        front=(extent if axis_extent_m is None else float(axis_extent_m))+.0075
        corner=max(front,half,extent+(.0075+half)/2**.5)
    else:
        front=extent+.0075
        corner=max(front,half)
    return dict(blade_front_m=round(front,6),blade_corner_reach_m=round(corner,6),blade_corner_inside_bread=bool(corner<=.065+1e-9))


def spread_stroke_sanity(extent_m,speed_scale,level_clearance_m=None,pattern='edge_to_edge',tool_length_m=.13):
    """Geometric preflight of the scripted stroke flags, not task success.

    The extent cap keeps the centre of the blade's front face inside the 65 mm bread half-side. It does not keep the
    whole blade inside: the leading corner can pass the edge on diagonal strokes (68.3 mm at extent 40 mm with a 65 mm
    blade), and the report gives that reach. The leveling pass reuses the clearance check.
    """
    extent=float(extent_m);speed=float(speed_scale)
    if not math.isfinite(extent) or not .03<=extent<=.0575:raise ValueError('--spread-extent-m must lie in [0.03, 0.0575] m so the centre of the blade front face stays inside the 0.065 m bread half-side')
    if not math.isfinite(speed) or not .5<=speed<=1.5:raise ValueError('--spread-speed-scale must lie in [0.5, 1.5]')
    return dict(stroke_extent_m=extent,speed_scale=speed,**blade_reach(pattern,extent,tool_length_m),
                level_clearance_preflight=None if level_clearance_m is None else spread_clearance_sanity(level_clearance_m))


def rheology_parameter_version(viscosity,cohesion):
    """Version label of the authored rheology; any value other than the frozen 50/2 gets its own label."""
    if viscosity==50. and cohesion==2.:return 'authored_dollop_rheology_v3'
    return f'authored_dollop_rheology_v4_viscosity_{viscosity:g}_cohesion_{cohesion:g}'


def dollop_geometry(name):
    """Lattice half-spans and the retainer walls derived from them (metres, cup-frame positions).

    Walls keep the 3 mm x and 2.5 mm y slack of the original cup around the lattice, the same
    6 mm wall thickness and 50 mm height, so 'narrow' reproduces the original retainer exactly.
    """
    nx,ny,nz=SPREAD_DOLLOPS[name]
    half_x,half_y=round((nx-1)*.0015,6),round((ny-1)*.0015,6)
    inner_x,inner_y=round(half_x+.003,6),round(half_y+.0025,6)
    wall_x,wall_y=round(inner_x+.003,6),round(inner_y+.003,6)
    length_x,length_y=round(2*inner_x,6),round(2*(inner_y+.006),6)
    return dict(lattice=(nx,ny,nz),half_span_m=(half_x,half_y),inner_half_size_m=(inner_x,inner_y),
                edge_margin_m=(round(.065-inner_x,6),round(.065-inner_y,6)),
                walls=[('left',[-wall_x,0,0],[.006,length_y,.05]),('right',[wall_x,0,0],[.006,length_y,.05]),
                       ('back',[0,-wall_y,0],[length_x,.006,.05]),('front',[0,wall_y,0],[length_x,.006,.05])])


def dollop_points(name,center,surface):
    """Initial particle lattice on the bread; order is k, j, i as in the original dollop."""
    geometry=dollop_geometry(name);nx,ny,nz=geometry['lattice'];half_x,half_y=geometry['half_span_m']
    return [[center[0]-half_x+i*.003,center[1]-half_y+j*.003,surface+.003+k*.003]
            for k in range(nz) for j in range(ny) for i in range(nx)]


def sweep_endpoints(target,center,extent):
    """Blade start and end positions in the bread plane, and the sweep axis."""
    start,end=np.array(center,float),np.array(center,float)
    if target in CENTRE_DIAGONAL_STROKES:
        end+=extent*np.array(CENTRE_DIAGONAL_STROKES[target],float)
        return start,end,None
    if target in CENTRE_OUT_STROKES:
        axis,direction=CENTRE_OUT_STROKES[target]
        end[axis]+=direction*extent
        return start,end,axis
    axis=1 if target in ['bottom_to_top','top_to_bottom'] else 0
    direction=1 if target in ['left_to_right','bottom_to_top'] else -1
    start[axis]-=direction*extent;end[axis]+=direction*extent
    return start,end,axis


def sweep_yaw(target):
    """Blade yaw in radians that keeps the blade perpendicular to the sweep direction."""
    if target in CENTRE_DIAGONAL_STROKES:
        x,y=CENTRE_DIAGONAL_STROKES[target];return math.pi/4 if x*y>0 else -math.pi/4
    return math.pi/2 if sweep_endpoints(target,np.zeros(2),.03)[2]==1 else 0.


def sweep_directions(cross_axis,centre_out,diagonal=False):
    """Sweep targets the environment accepts; a model can issue exactly this list."""
    directions=['left_to_right','right_to_left']+(['bottom_to_top','top_to_bottom'] if cross_axis else [])
    if centre_out:directions+=[t for t,(axis,_) in CENTRE_OUT_STROKES.items() if axis==0 or cross_axis]
    if diagonal and cross_axis:directions+=list(CENTRE_DIAGONAL_STROKES)
    return directions


def stroke_extent(args,target):
    """Half stroke length of one sweep; only centre_star's axis targets can differ from --spread-extent-m."""
    if args.clip not in SPREAD_GROUPS:return .14
    if args.spread_stroke_pattern=='centre_star' and target in CENTRE_OUT_STROKES and args.spread_axis_extent_m is not None:return args.spread_axis_extent_m
    return args.spread_extent_m


def pattern_targets(pattern,cross_axis):
    """Centre-based sweep targets a stroke pattern adds, in scripted order; none for edge_to_edge."""
    if pattern=='centre_out':return [t for t,(axis,_) in CENTRE_OUT_STROKES.items() if axis==0 or cross_axis]
    if pattern=='centre_diagonal':return list(CENTRE_DIAGONAL_STROKES)
    if pattern=='centre_star':return list(CENTRE_DIAGONAL_STROKES)+list(CENTRE_OUT_STROKES)
    return []


def scripted_strokes(a,meta):
    """Scripted control sweeps as (direction, clearance_m or None = work clearance) and their speed scale.

    Defaults are the frozen pattern: 3 x-strokes for spread clips, 1 for 148, the 4-stroke
    cross-axis sequence when requested, all at the work clearance and speed .8. The optional
    leveling pass appends one left_to_right stroke at its own clearance (spread clips only).
    """
    spread=a.clip in SPREAD_GROUPS
    if spread and a.spread_stroke_pattern!='edge_to_edge':strokes=pattern_targets(a.spread_stroke_pattern,a.spread_cross_axis)
    else:strokes=meta['cross_axis_strokes']['sequence'] if a.spread_cross_axis else ['left_to_right','right_to_left','left_to_right'] if spread else ['left_to_right']
    strokes=[(t,None) for t in strokes]
    if spread and a.spread_level_clearance_m is not None:strokes.append(('left_to_right',a.spread_level_clearance_m))
    return strokes,a.spread_speed_scale if spread else .8


def build_scene(args,out):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema
    from build_interaction_scenes import body,shape
    from build_missing_task_models import camera,rod
    from interaction_geometry import joint_graph,forward_kinematics,palm_ik,author_pose
    from omni.physx.scripts import particleUtils,physicsUtils
    spread=args.clip in SPREAD_GROUPS;group=ROOT/'motion_player/task_models/groups'/SPREAD_GROUPS.get(args.clip,'spread_jelly')
    src=group/('material_initial.usda' if spread else 'initial.usda')
    path=out/'initial.usda';stage=Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths=[os.path.relpath(src,out)]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    spec=json.loads((group/'material_scene.json').read_text())
    # This is an authored clamp on the board/bread, not recovered source geometry.
    for n in ['cutting_board','bread_slice']:
        UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath('/World/Objects/'+n)).CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath('/World/Objects/'+n)).CreateEnableCCDAttr(False)
    for n in ['spread_jar','spreader']:
        stage.GetPrimAtPath('/World/Objects/'+n).SetActive(False)
    center=np.array([.48,.17]);surface=.848 if spread else .83
    for name,z in [('cutting_board',.812),('bread_slice',.836)]:
        stage.GetPrimAtPath('/World/Objects/'+name).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*center,z))
    sample=next(x for x in json.loads((ROOT/'motion_player/index.json').read_text())['samples'] if x['number']==args.clip)
    meta=dict(clip=args.clip,sample=sample,source_scene=str(src.relative_to(ROOT)),source_scene_sha256=sha(src),
              embodiment='G1_fixed_base_physically_mounted_tool' if args.embodiment=='g1' else 'Cartesian_three_prismatic_joint_tool_fixture',
              source_environment_reconstructed=False,source_motion_replayed=False,
              material='refined PhysX PBD material with authored rheology' if spread else 'conserved dynamic loose dry-residue cubes and rigid towel-pad',
              assumptions=['Bread/pan is fixtured','Tool is mounted, acquisition not evaluated',
                'Procedural material task, no claim of source reconstruction or real-food rheology',
                'Explicit persona A/B preference is designed; released user metadata preserved separately'],
              surface_center_m=center.tolist(),surface_z_m=surface)
    if spread:
        # A pre-deposited dollop is the declared initial condition; it does not
        # satisfy coverage and no material is teleported after simulation starts.
        old=np.asarray(UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get())
        dollop=dollop_geometry(args.spread_dollop)
        points=dollop_points(args.spread_dollop,center,surface)
        assert len(points)==len(old)*8==3520
        prim=UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles'))
        prim.GetPointsAttr().Set([Gf.Vec3f(*q) for q in points]);prim.GetVelocitiesAttr().Set([Gf.Vec3f(0)]*len(points))
        prim.GetWidthsAttr().Set([.003]*len(points))
        # Same total volume/mass, half rest spacing/radius: the original 6 mm
        # resolution cannot represent the required ~2.7 mm deposited layer.
        system=PhysxSchema.PhysxParticleSystem(stage.GetPrimAtPath('/World/MaterialSystem'))
        system.CreateContactOffsetAttr(.0025);system.CreateRestOffsetAttr(.002)
        system.CreateParticleContactOffsetAttr(.0025);system.CreateSolidRestOffsetAttr(.002);system.CreateFluidRestOffsetAttr(.0015)
        mass=UsdPhysics.MassAPI.Apply(prim.GetPrim());mass.CreateMassAttr(spec['material_model']['particle_mass_kg']*len(old))
        material=PhysxSchema.PhysxPBDMaterialAPI(stage.GetPrimAtPath('/World/ParticleMaterial'))
        material.CreateViscosityAttr(args.spread_viscosity);material.CreateCohesionAttr(args.spread_cohesion)
        substance=spec['material_model']['substance_id']
        meta.update(initial_material_condition=f"Pre-deposited {args.spread_dollop} {substance.replace('_',' ')} dollop; jar retrieval excluded",
                    initial_dollop=dict(footprint=args.spread_dollop,lattice_xyz=list(dollop['lattice']),lattice_spacing_m=.003,
                                        lattice_half_span_m=list(dollop['half_span_m']),edge_margin_m=list(dollop['edge_margin_m']),
                                        scope='Authored initial condition, not recovered from the source recording; total material is unchanged at 3520 particles and 45 mL'),
                    particle_count=len(points),particle_volume_m3=spec['material_model']['particle_volume_ml']*1e-6/8,
                    material_parameters={**spec['material_model'],'refinement_factor':8,'count':len(points),
                        'particle_volume_ml':spec['material_model']['particle_volume_ml']/8,
                        'particle_mass_kg':spec['material_model']['particle_mass_kg']/8,
                        'fluid_rest_offset_m':.0015,'particle_contact_offset_m':.0025,
                        'viscosity':args.spread_viscosity,'cohesion':args.spread_cohesion,
                        'parameter_version':rheology_parameter_version(args.spread_viscosity,args.spread_cohesion),'source_rheology_calibrated':False},criteria=SPREAD)
        if args.spread_confinement:
            # Authored workholding fixture: real prismatic actuation releases
            # the initial dollop. Never relocate or recreate material particles.
            UsdGeom.Xform.Define(stage,'/World/Retainer')
            anchor_position=np.array([*center,surface+.23])
            cup_position=np.array([*center,surface+.026])
            body(stage,'/World/Retainer/base',anchor_position,1.)
            anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Retainer/anchor')
            anchor.CreateBody1Rel().SetTargets(['/World/Retainer/base'])
            anchor.CreateLocalPos0Attr(Gf.Vec3f(*anchor_position))
            UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
            body(stage,'/World/Retainer/cup',cup_position,.15)
            for name,position,size in dollop['walls']:
                shape(stage,'/World/Retainer/cup/'+name,position,size,(.25,.5,.3))
            joint=UsdPhysics.PrismaticJoint.Define(stage,'/World/Retainer/lift')
            joint.CreateBody0Rel().SetTargets(['/World/Retainer/base']);joint.CreateBody1Rel().SetTargets(['/World/Retainer/cup'])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*(cup_position-anchor_position)));joint.CreateAxisAttr('Z')
            joint.CreateLowerLimitAttr(0.);joint.CreateUpperLimitAttr(.16)
            drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear')
            drive.CreateStiffnessAttr(10000.);drive.CreateDampingAttr(200.);drive.CreateMaxForceAttr(100.)
            meta['initial_confinement']={'type':'authored_joint_driven_lift_retainer','path':'/World/Retainer',
                'release_lift_m':.14,'initial_inside_size_m':[round(2*x,6) for x in dollop['inner_half_size_m']],
                'particle_pose_writes':False,'initial_baseline_after_settling':True}
            meta['assumptions'].append('Authored mechanical initial retainer; release is a separate physical fixture action')
        if args.spread_dollop!='narrow':
            meta['assumptions'].append(f"Initial dollop footprint changed from the upstream narrow {'x'.join(map(str,SPREAD_DOLLOPS['narrow']))} lattice to {args.spread_dollop} {'x'.join(map(str,dollop['lattice']))}; same particle count and volume, retainer walls derived from the lattice")
        if args.spread_stroke_pattern!='edge_to_edge':
            meta['centre_out_strokes']=dict(pattern=args.spread_stroke_pattern,targets=pattern_targets(args.spread_stroke_pattern,args.spread_cross_axis),
                                            stroke_extent_m=args.spread_extent_m,axis_extent_m=args.spread_axis_extent_m,**blade_reach(args.spread_stroke_pattern,args.spread_extent_m,args.spread_tool_length_m,args.spread_axis_extent_m),
                                            exposed_to_model='env.targets lists these sweep targets; a model issues them with the same sweep skill')
            meta['assumptions'].append('Centre-out sweep targets are an authored toolpath: the blade lowers at the bread centre and pushes outward, stopping at the declared extent'+({'centre_diagonal':', with the blade at 45 degrees yaw on targets toward the bread corners','centre_star':', with the blade at 45 degrees yaw on targets toward the bread corners and square-on on targets toward the edges'}.get(args.spread_stroke_pattern,''))+'; which targets to use and in what order is left to the controller')
    else:
        for name in ['MaterialParticles','MaterialSystem']:
            prim=stage.GetPrimAtPath('/World/'+name)
            if prim:prim.SetActive(False)
        stage.GetPrimAtPath('/World/Objects/cutting_board').SetActive(False)
        stage.GetPrimAtPath('/World/Objects/bread_slice').SetActive(False)
        pan=body(stage,'/World/Objects/pan',[*center,.82],1.,True)
        shape(stage,str(pan.GetPath())+'/Surface',(0,0,0),(.1,.1,.02),(.24,.28,.31),'cylinder')
        shape(stage,str(pan.GetPath())+'/Handle',(-.16,0,-.005),(.14,.025,.02),(.12,.15,.16))
        dirt=[]
        for x in np.linspace(-.06,.06,9):
            for y in np.linspace(-.06,.06,9):
                n=len(dirt);p=f'/World/Dirt/dirt_{n:03d}';pos=[center[0]+x,center[1]+y,surface+.005]
                body(stage,p,pos,.0004);shape(stage,p+'/Particle',(0,0,0),(.006,.006,.006),(.42,.17,.055))
                dirt.append(p)
        meta.update(dirt_paths=dirt,criteria=CLEAN,initial_material_condition='81 loose dry residues on the outside flat pan surface; no cloth/liquid claim')
    # A constant mount pose is calibrated before the trial, never retargeting
    # observations or authoring poses while executing the task.
    tool_start=np.array([center[0]-.14,center[1],surface+.13])
    size=[.015,args.spread_tool_length_m,.010] if spread else [.020,.210,.012]
    if spread and not math.isclose(args.spread_tool_length_m,.13):
        meta['assumptions'].append(f"Authored spreading blade length changed from 130 mm to {args.spread_tool_length_m*1000:g} mm; same width, thickness and mass")
    body(stage,'/World/Tool',tool_start,.08)
    shape(stage,'/World/Tool/Pad',(0,0,0),size,(.75,.78,.81) if spread else (.15,.53,.65))
    meta.update(tool_size_m=size,tool_initial_position_m=tool_start.tolist(),
                work_clearance_m=args.spread_clearance_m if spread else .0035)
    if spread:
        meta.update(clearance_preflight=spread_clearance_sanity(args.spread_clearance_m),stroke_extent_m=args.spread_extent_m)
        if args.spread_level_clearance_m is not None:meta['level_stroke']=dict(direction='left_to_right',clearance_preflight=spread_clearance_sanity(args.spread_level_clearance_m))
    if args.embodiment=='fixture':
        stage.GetPrimAtPath('/World/Robot').SetActive(False)
        UsdGeom.Xform.Define(stage,'/World/Actuator')
        prev='/World/Actuator/base'
        body(stage,prev,tool_start,1.)
        anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Actuator/base_anchor')
        anchor.CreateBody1Rel().SetTargets([prev]);anchor.CreateLocalPos0Attr(Gf.Vec3f(*tool_start))
        UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
        for i,axis in enumerate('XYZ'):
            name='/World/Actuator/link_'+axis if i<2 or args.spread_cross_axis else '/World/Tool'
            if name!='/World/Tool':body(stage,name,tool_start,.2)
            PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(name)).CreateDisableGravityAttr(True)
            j=UsdPhysics.PrismaticJoint.Define(stage,'/World/Actuator/joint_'+axis)
            j.CreateBody0Rel().SetTargets([prev])
            j.CreateBody1Rel().SetTargets([name]);j.CreateAxisAttr(axis)
            j.CreateLowerLimitAttr(-.4);j.CreateUpperLimitAttr(.4)
            drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'linear')
            drive.CreateStiffnessAttr(20000);drive.CreateDampingAttr(300);drive.CreateMaxForceAttr(150)
            prev=name
        meta.update(robot_path='/World/Actuator',initial_joint_positions={'joint_'+x:0. for x in 'XYZ'})
        if args.spread_cross_axis:
            # A real fourth drive rotates the blade above the bread. Rotating
            # a recorded tool pose directly would not be an executable robot.
            PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath('/World/Tool')).CreateDisableGravityAttr(True)
            j=UsdPhysics.RevoluteJoint.Define(stage,'/World/Actuator/joint_yaw')
            j.CreateBody0Rel().SetTargets([prev]);j.CreateBody1Rel().SetTargets(['/World/Tool'])
            j.CreateAxisAttr('Z');j.CreateLowerLimitAttr(-180.);j.CreateUpperLimitAttr(180.)
            drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular')
            drive.CreateStiffnessAttr(300.);drive.CreateDampingAttr(30.);drive.CreateMaxForceAttr(10.)
            meta['initial_joint_positions']['joint_yaw']=0.
            meta['embodiment']='Cartesian_three_prismatic_plus_rotary_tool_fixture'
            meta['cross_axis_strokes']={'rotation':'physical yaw drive while tool is above bread',
                                       'sequence':['left_to_right','bottom_to_top','right_to_left','top_to_bottom']}
    else:
        q=spec['initial_joint_positions_rad'];graph=joint_graph(stage)
        # The offset positions the mounted pad below/in front of the left palm.
        offset=np.array([.12,0,-.20]);palm_target=tool_start-offset
        palm_path='/World/Robot/left_hand/left_hand_palm_link'
        original=forward_kinematics(*graph,q)[palm_path]
        rot=original[:3,:3]
        fit,err=palm_ik(stage,q,'left',palm_target,rot,graph,movable_waist=True)
        if err['position_m']>.005:raise RuntimeError(('Initial mounted-tool IK',err))
        poses=forward_kinematics(*graph,fit);author_pose(stage,poses)
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
            if prim.IsA(UsdPhysics.RevoluteJoint):
                value=float(fit[prim.GetName()]);drive=UsdPhysics.DriveAPI.Apply(prim,'angular')
                drive.CreateTargetPositionAttr(math.degrees(value));drive.CreateStiffnessAttr(2000);drive.CreateDampingAttr(90);drive.CreateMaxForceAttr(180)
                prim.GetAttribute('state:angular:physics:position').Set(math.degrees(value))
        actual=poses[palm_path];local=actual[:3,:3].T@(tool_start-actual[:3,3]);localrot=Rotation.from_matrix(actual[:3,:3].T).as_quat()
        mount=UsdPhysics.FixedJoint.Define(stage,'/World/ToolMount')
        mount.CreateBody0Rel().SetTargets([palm_path]);mount.CreateBody1Rel().SetTargets(['/World/Tool'])
        mount.CreateLocalPos0Attr(Gf.Vec3f(*local));mount.CreateLocalRot0Attr(Gf.Quatf(localrot[3],Gf.Vec3f(*localrot[:3])))
        mount.CreateExcludeFromArticulationAttr(False)
        # The visible slender mount is a rigid attachment, not a claimed grasp.
        rod(stage,'/World/Tool/Mount',-offset,np.zeros(3),.006,(.3,.35,.4),collision=False)
        meta.update(robot_path='/World/Robot',initial_joint_positions=fit,palm_rotation=rot.tolist(),
                    mount_offset_world=offset.tolist(),initial_ik_error=err,tool_mount='fixed joint to left palm; explicitly not frictional grasp')
    camera(stage,(1.18,-.82,1.24),(.62,.04,.88),focal=38)
    stage.GetRootLayer().Save();meta['scene_sha256']=sha(path)
    (out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')
    return path,meta


class MaterialEnvironment:
    def __init__(self,args,out,meta,stage,world,robot,tool,dirt,sim):
        self.args,self.out,self.meta=args,out,meta
        self.stage,self.world,self.robot,self.tool,self.dirt,self.sim=stage,world,robot,tool,dirt,sim
        self.dt=1/240;self.t=0.;self.frames=[];self.events=[];self.trace=[];self.contact_impulse=0.;self.material_contact_impulse=0.;self.n=0
        self.names=list(robot.dof_names);self.command=np.array([meta['initial_joint_positions'].get(x,0.) for x in self.names])
        self.initial_q=self.command.copy();self.initial_tool=np.array(meta['tool_initial_position_m'])
        self.first_work_time=None;self.first_work_command_time=None;self.deliberate_pause=0.;self.work_actions=[]
        self.pause_measurements=[]
        self.previous_skill=None;self.retainer_target=0.;self.yaw_target=0.
        if args.embodiment=='g1':
            from interaction_geometry import joint_graph
            self.graph=joint_graph(stage)
        self.skills={'move':'Move mounted tool above target safely; this does not touch material.',
                     'sweep':'Lower mounted tool to physical work height then sweep along x across target. target=left_to_right or right_to_left. Does not change material state except through physics.',
                     'hold':'Hold current joint drive targets for duration_s. Physics continues.',
                     'observe':'Return current measured state after one physics sample.',
                     'done':'Settle and stop. Independent checker determines success.'}
        if meta.get('initial_confinement'):
            self.skills['release']='Lift the authored initial dollop retainer with its physical joint drive before spreading. This releases workholding; it does not write particle states.'
        self.targets=['left','right','center','left_to_right','right_to_left']
        if args.spread_cross_axis:
            self.targets+=['bottom_to_top','top_to_bottom']
            self.skills['sweep']+=' Cross-axis fixture also accepts bottom_to_top/top_to_bottom with physical blade yaw above the bread.'
        self.centre_out=args.clip in SPREAD_GROUPS and args.spread_stroke_pattern in ['centre_out','centre_star']
        self.centre_diagonal=args.clip in SPREAD_GROUPS and args.spread_stroke_pattern in ['centre_diagonal','centre_star']
        if self.centre_out or self.centre_diagonal:
            extra=sorted(pattern_targets(args.spread_stroke_pattern,args.spread_cross_axis))  # sorted: the scripted order is not a hint to a model
            self.targets+=extra
            where={'centre_diagonal':f"{args.spread_extent_m*1000:g} mm from the bread centre along each axis, with the blade at 45 degrees",
                   'centre_star':f"{args.spread_extent_m*1000:g} mm from the bread centre along each axis on the corner targets, with the blade at 45 degrees, and {(args.spread_axis_extent_m or args.spread_extent_m)*1000:g} mm from it on the edge targets"}.get(args.spread_stroke_pattern,f"{args.spread_extent_m*1000:g} mm from the bread centre")
            self.skills['sweep']+=f" Also accepts {', '.join(extra)}: lower at the bread centre, then push outward and stop with the blade centre {where}."
    def sample(self,label):
        from pxr import UsdGeom
        tp,tq=self.tool.get_world_poses();force=np.asarray(self.tool.get_net_contact_forces(dt=self.dt))[0]
        if self.args.clip in SPREAD_GROUPS:
            points=np.asarray(UsdGeom.Points(self.stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get(),float)
            m=spreading(points,self.meta['surface_center_m'],self.meta['surface_z_m'],self.meta['particle_volume_m3'])
            positions=points
            rotation=Rotation.from_quat([*tq[0][1:],tq[0][0]]).as_matrix()
            local=(points-tp[0])@rotation
            gap=np.linalg.norm(np.maximum(np.abs(local)-np.array(self.meta['tool_size_m'])/2,0),axis=1)
            near=int((gap<=self.meta['material_parameters']['particle_contact_offset_m']).sum())
        else:
            positions,dirt_quats=self.dirt.get_world_poses();positions=np.asarray(positions)
            m=cleaning(positions,self.meta['surface_center_m'],self.meta['surface_z_m'])
        if not np.isfinite(np.r_[positions.ravel(),tp.ravel(),tq.ravel(),force]).all():raise RuntimeError('Nonfinite measured state')
        f=dict(t=self.t,label=label,metrics=m,tool_position_m=tp[0].tolist(),tool_quaternion_wxyz=tq[0].tolist(),tool_contact_force_N=float(np.linalg.norm(force)))
        if self.args.clip in SPREAD_GROUPS:
            f['particle_tool_proximity_count']=near
            f['contact_measurement_scope']='Geometric proximity at actual PBD contact offset; rigid-body force sensor does not report PBD impulses'
        if self.args.clip==148:
            f['tool_dirt_contact_force_N']=float(np.linalg.norm(self.tool.get_contact_force_matrix(dt=self.dt),axis=-1).sum())
        if hasattr(self,'robot_contacts'):
            contact=np.linalg.norm(self.robot_contacts.get_contact_force_matrix(dt=self.dt),axis=-1)
            index=np.unravel_index(contact.argmax(),contact.shape)
            f['robot_surface_contact']={'maximum_N':float(contact[index]),'body':self.robot_contacts.prim_paths[index[0]]}
        if hasattr(self,'retainer'):
            rp,rq=self.retainer_body.get_world_poses()
            f['retainer_position_m']=rp[0].tolist();f['retainer_quaternion_wxyz']=rq[0].tolist()
            f['retainer_joint_m']=float(self.retainer.get_joint_positions()[0][0])
        self.frames.append(f)
        self.trace.append(dict(t=self.t,joint_positions_rad=self.robot.get_joint_positions()[0].tolist(),
                               positions=positions.copy(),tool_position=tp[0].copy(),tool_quaternion=tq[0].copy(),label=label))
        if self.args.clip==148:self.trace[-1]['dirt_quaternions']=np.asarray(dirt_quats).copy()
        return f
    def step(self,q,label):
        if hasattr(self,'retainer'):self.retainer.set_joint_position_targets(np.array([[self.retainer_target]],np.float32))
        self.robot.set_joint_position_targets(np.asarray([q],np.float32));self.sim.simulate(self.dt,self.t);self.sim.fetch_results();self.t+=self.dt;self.n+=1
        force=np.asarray(self.tool.get_net_contact_forces(dt=self.dt))[0]
        self.contact_impulse+=float(np.linalg.norm(force))*self.dt
        if self.args.clip==148:
            material_force=float(np.linalg.norm(self.tool.get_contact_force_matrix(dt=self.dt),axis=-1).sum())
            self.material_contact_impulse+=material_force*self.dt
        if self.first_work_time is None and ('contact_sweep' in label or 'lower' in label) and np.linalg.norm(force)>.001:
            self.first_work_time=self.t
        if self.n%8==0:self.sample(label)
        if self.n%240==0:
            # Updating USD is required for PBD readback; app.update itself does
            # not substitute for explicit simulation advancement.
            pass
    def hold(self,duration,label):
        for _ in range(max(1,round(duration/self.dt))):self.step(self.command,label)
    def move(self,target,duration,label):
        start=self.robot.get_joint_positions()[0].copy()
        if self.args.embodiment=='fixture':
            end=np.array([self.yaw_target if n=='joint_yaw' else target['XYZ'.index(n[-1])]-self.initial_tool['XYZ'.index(n[-1])] for n in self.names]);keys=np.array([start,end])
        else:
            from interaction_geometry import palm_ik,forward_kinematics
            current=dict(zip(self.names,start));actual=forward_kinematics(*self.graph,current)['/World/Robot/left_hand/left_hand_palm_link'][:3,3]
            goal=np.asarray(target)-np.array(self.meta['mount_offset_world']);keys=[]
            for w in np.linspace(0,1,13):
                current,err=palm_ik(self.stage,current,'left',actual*(1-w)+goal*w,np.array(self.meta['palm_rotation']),self.graph,movable_waist=True)
                if err['position_m']>.006:raise RuntimeError('IK position error '+str(err))
                keys.append([current[x] for x in self.names])
            keys=np.array(keys);duration=max(duration,float(np.abs(np.diff(keys,axis=0)).sum(0).max())/.45)
        for i in range(max(1,round(duration/self.dt))):
            w=min(1.,(i+1)*self.dt/duration);w=w*w*(3-2*w);loc=w*(len(keys)-1);lo=min(len(keys)-2,int(loc));q=keys[lo]*(1-(loc-lo))+keys[lo+1]*(loc-lo)
            self.step(q,label)
        self.command=keys[-1].copy();p=self.tool.get_world_poses()[0][0];err=float(np.linalg.norm(p-target))
        yaw_error=abs(float(self.robot.get_joint_positions()[0][self.names.index('joint_yaw')])-self.yaw_target) if self.args.spread_cross_axis else 0.
        return dict(status='success' if err<.018 and yaw_error<.03 else 'failed',tool_target_error_m=err,yaw_target_error_rad=yaw_error)
    def observe(self):
        f=self.frames[-1];return dict(time_s=self.t,clip=self.args.clip,measurements=f['metrics'],
             tool_position_m=f['tool_position_m'],tool_contact_force_N=f['tool_contact_force_N'],
             contact_impulse_N_s=self.contact_impulse,tool_dirt_contact_impulse_N_s=self.material_contact_impulse,
             robot_surface_contact=f.get('robot_surface_contact'),initial_metrics=self.initial['metrics'],
             deliberate_pre_work_pause_s=self.deliberate_pause,
             persona={'id':self.args.persona,'source':'designed_explicit_preference_not_inferred_from_dataset',
                      'instruction':'Deliberately pause for at least 2 seconds before the first material work action.' if self.args.persona=='A' else 'Begin material work without a deliberate pause exceeding 0.25 seconds.'},
             released_user_information=self.meta.get('released_user_information',{}),
             limitations=self.meta['assumptions'],embodiment=self.meta['embodiment'],
             initial_retainer=f.get('retainer_joint_m'),particle_tool_proximity_count=f.get('particle_tool_proximity_count'),
             contact_measurement_scope=f.get('contact_measurement_scope','Direct rigid-body contact impulse measurement'))
    def execute(self,a):
        try:
            result=self._execute(a);self.previous_skill=a['skill'];return result
        except RuntimeError as exc:
            if not str(exc).startswith('IK position error'):raise
            self.previous_skill=a['skill']
            return dict(status='failed',reason=str(exc),feedback='No fallback executed; inspect current measured pose and choose another action.')
    def _execute(self,a):
        skill=a['skill'];duration=float(a.get('duration_s',1));speed=float(a.get('speed_scale',1));target=a.get('target','none')
        if skill=='release':
            if not hasattr(self,'retainer'):return dict(status='failed',reason='No retainer in this variant')
            if self.first_work_command_time is None:self.first_work_command_time=self.t
            start=self.retainer_target
            for value in np.linspace(start,self.meta['initial_confinement']['release_lift_m'],480):
                self.retainer_target=float(value);self.step(self.command,'policy:release_retainer')
            actual=float(self.retainer.get_joint_positions()[0][0]);error=abs(actual-self.retainer_target)
            return dict(status='success' if error<.003 else 'failed',retainer_actual_lift_m=actual,error_m=error)
        if skill in ['hold','observe','done']:
            duration=duration if skill=='hold' else .04 if skill=='observe' else 1.
            before=self.sample('before_'+skill)
            self.hold(duration,'policy:'+skill)
            if skill=='hold' and self.first_work_command_time is None:
                rows=[f for f in self.frames if f['t']>=before['t']-1e-9]
                pause=stationary_pause(rows);pause['continuous_duration_s']=pause['actual_s'] if pause['still'] else 0.
                if (pause['still'] and self.previous_skill=='hold' and self.pause_measurements
                    and self.pause_measurements[-1]['still']
                    and abs(self.pause_measurements[-1]['end_s']-pause['start_s'])<1e-8):
                    pause['continuous_duration_s']+=self.pause_measurements[-1]['continuous_duration_s']
                self.pause_measurements.append(pause)
                if pause['still']:self.deliberate_pause=max(self.deliberate_pause,pause['continuous_duration_s'])
            return dict(status='success',finished=skill=='done')
        c=np.array(self.meta['surface_center_m']);z=self.meta['surface_z_m'];half=self.meta['tool_size_m'][2]/2
        if skill=='move':
            if target not in ['left','right','center']:return dict(status='failed',reason='Move target must be left/right/center')
            x=c[0]+{'left':-.14,'right':.14,'center':0}[target]
            return self.move(np.array([x,c[1],z+.12]),2/speed,'policy:move_'+target)
        if skill=='sweep':
            directions=sweep_directions(self.args.spread_cross_axis,self.centre_out,self.centre_diagonal)
            if target not in directions:return dict(status='failed',reason='Sweep requires an available direction')
            if self.first_work_command_time is None:self.first_work_command_time=self.t
            self.work_actions.append(target)
            extent=stroke_extent(self.args,target)
            workz=z+half+float(a.get('clearance_m',self.meta['work_clearance_m']))  # clearance_m is set only by the scripted leveling pass
            start_xy,end_xy,_=sweep_endpoints(target,c,extent)
            self.yaw_target=sweep_yaw(target)
            # This skill is a bounded mounted-tool sweep, not task-dependent
            # state writing. Each submove is performed by physical joint drives.
            for p,sec,part in [(np.array([*start_xy,z+.12]),1.5,'above'),
                                (np.array([*start_xy,workz]),1.5,'lower'),
                                (np.array([*end_xy,workz]),4.,'contact_sweep'),
                                (np.array([*end_xy,z+.12]),1.5,'retract')]:
                result=self.move(p,sec/speed,'policy:'+part)
                if result['status']!='success':return result
            return dict(status='success',measured_after=self.frames[-1]['metrics'])
        return dict(status='failed',reason='Unknown skill')
    def record(self,events):
        self.events=events;(self.out/'autonomous_events.json').write_text(json.dumps(events,indent=2)+'\n')
    def evaluate(self):
        if self.args.clip==148:result=check_clean(self.initial,self.frames,self.material_contact_impulse)
        else:
            from interaction_scoring import score
            config=json.loads((ROOT/f'motion_player/task_models/clips/{self.args.clip}/criteria_binding.json').read_text())['bound_config']
            def frame(f):
                values={**f['metrics'],'substance_id':self.meta['material_parameters']['substance_id']}
                return {'t':f['t'],'measurements':{k:dict(value=values[k],unit='1',entity_id='bread_slice',valid=True,source='simulator_state') for k in ['coverage_fraction','thickness_cv','substance_id']}}
            result,bound,scorer=score(dict(number=self.args.clip,goals={},checker='food_spreading'),config,frame(self.initial),[frame(f) for f in self.frames])
            (self.out/'scorer_input.json').write_text(json.dumps(scorer,indent=2));(self.out/'bound_config.json').write_text(json.dumps(bound,indent=2))
        persona=self.first_work_command_time is not None and (self.deliberate_pause>=2.-1e-6 if self.args.persona=='A' else self.deliberate_pause<=.25)
        return dict(task=result,persona_constraint_satisfied=bool(persona),
                    personalized_goal_state_task_success=result['outcome']=='PASS' and persona,
                    deliberate_pre_work_pause_s=self.deliberate_pause,first_work_time_s=self.first_work_time,
                    first_work_command_time_s=self.first_work_command_time,pause_measurements=self.pause_measurements)


def parser():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=[117,118,148,198],required=True)
    p.add_argument('--mode',choices=['reference','no-action','wrong-action','wrong-persona','release-only','astra'],required=True)
    p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--planner-spool',type=Path)
    p.add_argument('--spread-confinement',action='store_true');p.add_argument('--spread-viscosity',type=float,default=50.);p.add_argument('--spread-cohesion',type=float,default=2.)
    p.add_argument('--spread-cross-axis',action='store_true');p.add_argument('--control-hold-s',type=float,default=15.)
    p.add_argument('--spread-clearance-m',type=float,default=.007)
    # Scripted-control stroke shape; spread clips only, 148 ignores them like the other --spread-* flags.
    p.add_argument('--spread-extent-m',type=float,default=.048,help='half stroke length in m, 0.03-0.0575 (default .048)')
    p.add_argument('--spread-axis-extent-m',type=float,default=None,help='half stroke length of the centre_star axis targets in m, 0.03-0.0575 (default: --spread-extent-m)')
    p.add_argument('--spread-level-clearance-m',type=float,default=None,help='append one left_to_right leveling stroke at this clearance in m')
    p.add_argument('--spread-speed-scale',type=float,default=.8,help='speed_scale of the scripted strokes, 0.5-1.5 (default .8)')
    p.add_argument('--spread-dollop',choices=sorted(SPREAD_DOLLOPS),default='narrow',help='initial dollop lattice; compact is 16x20x11 with retainer walls derived from it, same 3520 particles and 45 mL (default narrow)')
    p.add_argument('--spread-stroke-pattern',choices=['edge_to_edge','centre_out','centre_diagonal','centre_star'],default='edge_to_edge',help='scripted sweep pattern; centre_out adds the centre_to_<edge> sweep targets to env.targets, centre_diagonal the centre_to_<corner> ones, centre_star both (corners first); the last two need --spread-cross-axis (default edge_to_edge)')
    p.add_argument('--spread-tool-length-m',type=float,default=.13,help='authored blade length in m, 0.04-0.13 (default .13); spread clips only')
    p.add_argument('--embodiment',choices=['fixture','g1'],default='fixture');p.add_argument('--out',type=Path,required=True)
    return p


def main():
    p=parser();a=p.parse_args()
    if a.spread_cross_axis and (a.clip not in SPREAD_GROUPS or a.embodiment!='fixture'):p.error('--spread-cross-axis is a spread-clip Cartesian calibration variant only')
    if a.spread_stroke_pattern in ['centre_diagonal','centre_star'] and not a.spread_cross_axis:p.error(f'--spread-stroke-pattern {a.spread_stroke_pattern} needs the yaw drive of --spread-cross-axis')
    if not math.isfinite(a.control_hold_s) or a.control_hold_s<=0:p.error('--control-hold-s must be finite and positive')
    if a.clip in SPREAD_GROUPS:
        if not math.isfinite(a.spread_tool_length_m) or not .04<=a.spread_tool_length_m<=.13:p.error('--spread-tool-length-m must lie in [0.04, 0.13] m')
        if a.spread_axis_extent_m is not None and a.spread_stroke_pattern!='centre_star':p.error('--spread-axis-extent-m applies to --spread-stroke-pattern centre_star only')
        try:
            if a.spread_axis_extent_m is not None:spread_stroke_sanity(a.spread_axis_extent_m,a.spread_speed_scale)
            spread_clearance_sanity(a.spread_clearance_m);spread_stroke_sanity(a.spread_extent_m,a.spread_speed_scale,a.spread_level_clearance_m,a.spread_stroke_pattern,a.spread_tool_length_m)
        except ValueError as exc:p.error(str(exc))
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(component_implementation='b05_components_v1',status='ERROR',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                runtime=dict(host=platform.node(),physics_hz=240),object_pose_commands_after_reset=0,particle_pose_commands_after_reset=0,
                implementation={n:sha(ROOT/'scripts'/n) for n in ['components_spread_clean.py','components_spread_clean_metrics.py']})
    snapshot=out/'tested_scripts';snapshot.mkdir()
    for name in ['components_spread_clean.py','components_spread_clean_metrics.py','interaction_geometry.py','interaction_scoring.py','v2d_autonomous_policy.py']:
        shutil.copy2(ROOT/'scripts'/name,snapshot/name)
    import osqp
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=4,create_new_stage=False,
                 extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
    env=None;planner=None
    try:
        import omni.usd,omni.physx,carb
        from omni.physx.bindings import _physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation,RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Usd,UsdPhysics
        carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_PARTICLES_TO_USD,True)
        carb.settings.get_settings().set_bool(_physx.SETTING_UPDATE_TO_USD,True)
        SimulationManager.enable_usd_notice_handler(True)
        path,meta=build_scene(a,out)
        user=next(x for x in json.loads((ROOT/'manifests/actionsense.json').read_text())['samples'] if x['sample_id']==meta['sample']['sample_id'])
        meta['released_user_information']=released_user_information(user)
        (out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')
        ctx=omni.usd.get_context();ctx.open_stage(str(path))
        for _ in range(10):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        world=World(physics_dt=1/240,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        if a.clip in SPREAD_GROUPS:world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
        robot=world.scene.add(Articulation(meta['robot_path'],name='robot'))
        tool_filters=meta['dirt_paths'] if a.clip==148 else ['/World/Objects/bread_slice']
        tool=world.scene.add(RigidPrim('/World/Tool',name='tool',reset_xform_properties=False,track_contact_forces=True,
            contact_filter_prim_paths_expr=tool_filters,max_contact_count=32768))
        dirt=world.scene.add(RigidPrim('/World/Dirt/dirt_.*',name='dirt',reset_xform_properties=False)) if a.clip==148 else None
        robot_contacts=None
        if a.embodiment=='g1':
            robot_paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            filters=['/World/Objects/pan' if a.clip==148 else '/World/Objects/bread_slice']
            robot_contacts=world.scene.add(RigidPrim(robot_paths,name='robot_contacts',reset_xform_properties=False,
                track_contact_forces=True,contact_filter_prim_paths_expr=[filters for _ in robot_paths],max_contact_count=32768))
        retainer=None;retainer_body=None
        if meta.get('initial_confinement'):
            retainer=world.scene.add(Articulation('/World/Retainer',name='retainer'))
            retainer_body=world.scene.add(RigidPrim('/World/Retainer/cup',name='retainer_body',reset_xform_properties=False))
        world.reset();q=np.array([[meta['initial_joint_positions'].get(x,0.) for x in robot.dof_names]],np.float32)
        if dirt is not None:
            meta['dirt_state_order']=list(dirt.prim_paths)
            (out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')
        robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros_like(q));robot.set_joint_position_targets(q)
        env=MaterialEnvironment(a,out,meta,stage,world,robot,tool,dirt,omni.physx.get_physx_simulation_interface())
        if robot_contacts is not None:env.robot_contacts=robot_contacts
        if retainer is not None:
            env.retainer=retainer;env.retainer_body=retainer_body
            retainer.set_joint_positions(np.zeros((1,1),np.float32));retainer.set_joint_velocities(np.zeros((1,1),np.float32))
        env.hold(1.,'initial_settle');env.initial=env.frames[-1]
        report.update(initial_metrics=env.initial['metrics'],embodiment=meta['embodiment'])
        print('MATERIAL_INITIAL',json.dumps(report['initial_metrics']),flush=True)
        if a.mode=='astra':
            if a.planner_spool is None:raise ValueError('--planner-spool required')
            from v2d_autonomous_policy import AutonomousPlanner,schema,run_loop
            task=dict(key=f'v2d_clip{a.clip}_material_components',clip_id=a.clip,
                      instruction=f"Spread {meta['material_parameters']['substance_id'].replace('_',' ')} on bread to coverage >=0.8, gain >=0.5 and thickness CV <=0.5." if a.clip in SPREAD_GROUPS else 'Clean loose dry residue from the pan using the mounted towel-pad.',
                      skills=env.skills,thresholds=meta['criteria'],persona=env.observe()['persona'],
                      scope=meta['assumptions'],model_controls='Only returned actions are executed, with no scripted fallback.')
            from component_source_context import load_context, attach_context
            task = attach_context(task, load_context(ROOT, a.clip))
            report['component_implementation'] = 'b05_components_v1'
            planner=AutonomousPlanner(a.planner_spool,task,schema(list(env.skills),['tool'],env.targets),max_decisions=12)
            report['autonomous']=run_loop(env,planner,max_actions=40,max_sim_seconds=180)
            report['astra_decisions']=planner.decisions
        elif a.mode in ['reference','wrong-persona']:
            if (a.persona=='A') != (a.mode=='wrong-persona'):env.execute(dict(skill='hold',duration_s=2.,target='none'))
            if hasattr(env,'retainer'):env.execute(dict(skill='release',duration_s=2.,target='none'))
            strokes,speed=scripted_strokes(a,meta);events=[]
            for target,clearance in strokes:
                start=env.t;action=dict(skill='sweep',target=target,speed_scale=speed,grip_scale=1.,duration_s=2.,object='tool',**({'clearance_m':clearance} if clearance is not None else {}))
                result=env.execute(action);events.append(dict(start_s=start,end_s=env.t,action=action,result=result));env.record(events)
                if result['status']!='success':break
            env.hold(1.,'final_settle')
        elif a.mode=='release-only':
            env.execute(dict(skill='release',target='none'));env.hold(a.control_hold_s,'release_only_no_spreading')
        elif a.mode=='wrong-action':
            env.execute(dict(skill='move',target='right',speed_scale=1.));env.hold(12.,'wrong_action_above_surface')
        else:env.hold(a.control_hold_s,'no_action')
        report.update(env.evaluate());report.update(status='COMPLETED',final_metrics=env.frames[-1]['metrics'],physics_seconds=env.t,
                    tool_contact_impulse_N_s=env.contact_impulse,tool_dirt_contact_impulse_N_s=env.material_contact_impulse,
                    recorded_samples=len(env.frames),is_astra_evaluation=a.mode=='astra')
        if a.clip in SPREAD_GROUPS:
            report['maximum_particle_tool_proximity_count']=max(f.get('particle_tool_proximity_count',0) for f in env.frames)
            report['PBD_contact_impulses_available']=False
        print('MATERIAL_RESULT',json.dumps({k:v for k,v in report.items() if k in ['status','task','final_metrics','embodiment']}),flush=True)
    except Exception:
        report['error']=traceback.format_exc();print(report['error'],flush=True)
    finally:
        if planner:planner.close('completed' if report['status']=='COMPLETED' else 'error')
        if env:
            (out/'measurements.json').write_text(json.dumps(env.frames,indent=2)+'\n')
            if env.trace:
                extra={'dirt_quaternions':np.array([x['dirt_quaternions'] for x in env.trace])} if a.clip==148 else {}
                if hasattr(env,'retainer'):
                    extra['retainer_positions']=np.array([f['retainer_position_m'] for f in env.frames])
                    extra['retainer_quaternions']=np.array([f['retainer_quaternion_wxyz'] for f in env.frames])
                np.savez_compressed(out/'trace.npz',times=np.array([x['t'] for x in env.trace]),
                    positions=np.array([x['positions'] for x in env.trace]),tool_positions=np.array([x['tool_position'] for x in env.trace]),
                    tool_quaternions=np.array([x['tool_quaternion'] for x in env.trace]),
                    joint_positions=np.array([x['joint_positions_rad'] for x in env.trace]),joint_names=np.array(env.names),
                    labels=np.array([x['label'] for x in env.trace]),**extra)
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');app.close()
    return 0 if report['status']=='COMPLETED' else 2


if __name__=='__main__':raise SystemExit(main())
