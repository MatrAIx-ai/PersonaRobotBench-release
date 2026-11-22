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
import zipfile
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
from components_material_registry import MATERIAL_GROUPS,SPREAD_CLIPS,CLEAN_CLIPS,NEW_MATERIAL_CLIPS,source_binding,substance
from components_spread_profile import PROFILE,CCD_PROFILE,FRICTION_PROFILE,CCD_PROFILES,PROFILES,validate_arguments as validate_spread_profile_arguments,validate_sources as validate_spread_profile_sources,validate_material_readback
from components_spread_clean_metrics import SPREAD,CLEAN,spreading,cleaning,check_clean,stationary_pause,released_user_information,spread_clearance_sanity,spread_stroke_geometry,corner_transfer_geometry,spread_particle_layout,OUTWARD_STROKES,DIAGONAL_STROKES,CORNER_TRANSFERS,EDGEWISE_TRANSFERS,edgewise_transfer_geometry,PITCHED_TRANSFERS,pitched_transfer_geometry


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_material_trace(path, **arrays):
    """Write lossless NPZ evidence with fast compression and unchanged arrays.

    Large particle traces otherwise keep the simulator and GPU lock alive for
    minutes after physics ends. Compression level 1 changes archive bytes only;
    dtype, shape, samples and numeric precision are preserved.
    """
    values={name:np.asarray(value) for name,value in arrays.items()}
    for name,value in values.items():
        if not name or '/' in name or '\\' in name or name in {'.','..'}:
            raise ValueError('Trace array names must be simple NPZ member names')
        if value.dtype.hasobject:
            raise ValueError('Trace evidence cannot contain pickled object arrays')
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1,allowZip64=True) as archive:
        for name,value in values.items():
            with archive.open(name+'.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array(stream,value,allow_pickle=False)


def configure_particle_friction(material, value=None):
    """Preserve inherited friction unless explicitly set; record actual USD value."""
    if value is not None:
        value=float(value)
        if not math.isfinite(value) or value<0:raise ValueError('Particle friction must be finite and nonnegative')
        material.CreateFrictionAttr(value)
    measured=float(material.GetFrictionAttr().Get())
    if not math.isfinite(measured) or measured<0:raise ValueError('Invalid authored particle friction')
    if value is not None and not math.isclose(measured,value,rel_tol=1e-6,abs_tol=1e-8):
        raise RuntimeError('Particle material friction readback mismatch')
    return measured


def configure_particle_interaction_friction(material, value=None, *, fluid=True):
    """Change only solid particle-particle friction for a physical diagnostic."""
    if value is not None:
        value=float(value)
        if fluid or not math.isfinite(value) or value<=0:
            raise ValueError('Particle friction scale requires solid particles and a positive finite value')
        material.CreateParticleFrictionScaleAttr(value)
    measured=float(material.GetParticleFrictionScaleAttr().Get())
    if not math.isfinite(measured) or measured<0:
        raise ValueError('Invalid authored particle friction scale')
    if value is not None and not math.isclose(measured,value,rel_tol=1e-6,abs_tol=1e-10):
        raise RuntimeError('Particle friction scale readback mismatch')
    return measured


def configure_particle_phase(particle_api, phase, rest_offset_m, resolution):
    """Opt-in constitutive diagnostic; never changes particle positions or mass.

    PhysX applies particle-particle friction and adhesion to solid particles;
    viscosity and cohesion are fluid-only. This does not calibrate real paste.
    """
    if phase not in ('fluid','adhesive-particles'):
        raise ValueError('Unknown spreading material phase')
    if resolution not in (1,2) or not math.isfinite(rest_offset_m) or rest_offset_m<=0:
        raise ValueError('Invalid particle packing geometry')
    if phase=='adhesive-particles' and 2*rest_offset_m>.003+1e-12:
        raise ValueError('Solid particle rest diameter exceeds initial spacing; set --spread-particle-rest-offset-m to at most 0.0015')
    if phase=='adhesive-particles':particle_api.CreateFluidAttr(False)
    measured=particle_api.GetFluidAttr().Get()
    if not isinstance(measured,bool) or measured!=(phase=='fluid'):
        raise RuntimeError('Particle material phase readback mismatch')
    return dict(phase=phase,fluid=measured,initial_spacing_m=.003/resolution,
                solid_rest_diameter_m=2*rest_offset_m/resolution,
                inactive_coefficients=[] if measured else ['viscosity','cohesion','surface_tension'],
                calibrated_against_source_material=False)


def configure_particle_ccd(system, enabled=False):
    """Record particle CCD and explicitly enable it for a physical diagnostic."""
    if not isinstance(enabled,bool):raise ValueError('Particle CCD option must be boolean')
    if enabled:system.CreateEnableCCDAttr(True)
    actual=system.GetEnableCCDAttr().Get()
    if not isinstance(actual,bool) or (enabled and actual is not True):
        raise RuntimeError('Particle CCD readback mismatch')
    return dict(enabled=actual,authored_override=enabled)


def configure_particle_rigid_contact(system,offset=None):
    """Change only rigid-body contact generation distance for a diagnostic."""
    rest=float(system.GetRestOffsetAttr().Get())
    if offset is not None:
        if not math.isfinite(offset) or offset<=rest:
            raise ValueError('Rigid contact offset must be finite and exceed the rest offset')
        system.CreateContactOffsetAttr(offset)
    actual=float(system.GetContactOffsetAttr().Get())
    particle=float(system.GetParticleContactOffsetAttr().Get())
    if not math.isfinite(actual) or actual<=rest or (offset is not None and not math.isclose(actual,offset,rel_tol=1e-6)):
        raise RuntimeError('Rigid contact offset readback mismatch')
    return dict(contact_offset_m=actual,rest_offset_m=rest,
                particle_contact_offset_m=particle,authored_override=offset is not None)


def configure_particle_solver(system,iterations=None):
    """Expose an explicit physical-only position-solver diagnostic."""
    if iterations is not None:
        if type(iterations) is not int or not 1<=iterations<=255:
            raise ValueError('Particle solver iterations must be an integer in [1,255]')
        system.CreateSolverPositionIterationCountAttr(iterations)
    actual=system.GetSolverPositionIterationCountAttr().Get()
    if type(actual) is not int or not 1<=actual<=255 or (iterations is not None and actual!=iterations):
        raise RuntimeError('Particle solver iteration readback mismatch')
    return dict(position_iterations=actual,authored_override=iterations is not None)


def configure_g1_solver(articulation,position_iterations=None,velocity_iterations=None):
    """Author an opt-in native solver change before physics initialization.

    SDK iteration setters only author USD, so a later getter alone cannot prove
    that a running articulation picked up the change. Scene construction calls
    this before saving/loading the initial stage; the default makes no writes.
    """
    requested=(position_iterations,velocity_iterations)
    override=any(value is not None for value in requested)
    if override and any(type(value) is not int or not 1<=value<=255 for value in requested):
        raise ValueError('Native G1 solver requires both integer iteration counts in [1,255]')
    if override:
        articulation.CreateSolverPositionIterationCountAttr(position_iterations)
        articulation.CreateSolverVelocityIterationCountAttr(velocity_iterations)
    actual=(articulation.GetSolverPositionIterationCountAttr().Get(),
            articulation.GetSolverVelocityIterationCountAttr().Get())
    if any(type(value) is not int or not 1<=value<=255 for value in actual) or (override and actual!=requested):
        raise RuntimeError('Native G1 solver iteration readback mismatch')
    return dict(position_iterations=actual[0],velocity_iterations=actual[1],
                authored_override=override,authored_before_physics_initialization=True,
                articulation_root=str(articulation.GetPrim().GetPath()))


def release_substep_count(label, requested=1):
    """Keep control timing fixed while diagnosing release contact integration."""
    if type(requested) is not int or requested not in (1,2,4):
        raise ValueError('Release substeps must be 1, 2 or 4')
    return requested if label=='policy:release_retainer' else 1


def build_scene(args,out):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema
    from build_interaction_scenes import body,shape
    from build_missing_task_models import camera,rod
    from interaction_geometry import joint_graph,forward_kinematics,palm_ik,author_pose
    from omni.physx.scripts import particleUtils,physicsUtils
    group=ROOT/'motion_player/task_models/groups/spread_jelly'
    src=group/('material_initial.usda' if args.clip in SPREAD_CLIPS else 'initial.usda')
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
    center=np.array([.48,.17]);surface=.848 if args.clip in SPREAD_CLIPS else .83
    for name,z in [('cutting_board',.812),('bread_slice',.836)]:
        stage.GetPrimAtPath('/World/Objects/'+name).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*center,z))
    sample,config_path,original_config=source_binding(ROOT,args.clip)
    meta=dict(clip=args.clip,sample=sample,task_group=MATERIAL_GROUPS[args.clip],
              original_config_path=str(config_path.relative_to(ROOT)) if original_config is not None else None,
              original_config_sha256=sha(config_path) if original_config is not None else None,source_scene=str(src.relative_to(ROOT)),source_scene_sha256=sha(src),
              embodiment='G1_fixed_base_physically_mounted_tool' if args.embodiment=='g1' else 'Cartesian_three_prismatic_joint_tool_fixture',
              source_environment_reconstructed=False,source_motion_replayed=False,
              material='refined PhysX PBD material with authored rheology' if args.clip in SPREAD_CLIPS else 'conserved dynamic loose dry-residue cubes and rigid towel-pad',
              assumptions=['Bread/pan is fixtured','Tool is mounted, acquisition not evaluated',
                'Procedural material task, no claim of source reconstruction or real-food rheology',
                'Explicit persona A/B preference is designed; released user metadata preserved separately'],
              surface_center_m=center.tolist(),surface_z_m=surface)
    if args.clip in SPREAD_CLIPS:
        # A pre-deposited dollop is the declared initial condition; it does not
        # satisfy coverage and no material is teleported after simulation starts.
        old=np.asarray(UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles')).GetPointsAttr().Get())
        resolution=getattr(args,'spread_resolution_scale',1)
        refinement=8*resolution**3
        points=spread_particle_layout(center,surface,resolution)
        assert len(points)==len(old)*refinement==3520*resolution**3
        prim=UsdGeom.Points(stage.GetPrimAtPath('/World/MaterialParticles'))
        prim.GetPointsAttr().Set([Gf.Vec3f(*q) for q in points]);prim.GetVelocitiesAttr().Set([Gf.Vec3f(0)]*len(points))
        prim.GetWidthsAttr().Set([.003/resolution]*len(points))
        # Same total volume/mass, half rest spacing/radius: the original 6 mm
        # resolution cannot represent the required ~2.7 mm deposited layer.
        system=PhysxSchema.PhysxParticleSystem(stage.GetPrimAtPath('/World/MaterialSystem'))
        solid_rest=args.spread_particle_rest_offset_m/resolution
        system.CreateContactOffsetAttr(.0025/resolution);system.CreateRestOffsetAttr(solid_rest)
        system.CreateParticleContactOffsetAttr(.0025/resolution);system.CreateSolidRestOffsetAttr(solid_rest);system.CreateFluidRestOffsetAttr(.0015/resolution)
        particle_ccd=configure_particle_ccd(system,getattr(args,'spread_particle_ccd',False))
        rigid_contact=configure_particle_rigid_contact(system,getattr(args,'spread_rigid_contact_offset_m',None))
        solver=configure_particle_solver(system,getattr(args,'spread_solver_position_iterations',None))
        mass=UsdPhysics.MassAPI.Apply(prim.GetPrim());mass.CreateMassAttr(spec['material_model']['particle_mass_kg']*len(old))
        material=PhysxSchema.PhysxPBDMaterialAPI(stage.GetPrimAtPath('/World/ParticleMaterial'))
        material.CreateViscosityAttr(args.spread_viscosity);material.CreateCohesionAttr(args.spread_cohesion)
        friction=configure_particle_friction(material,getattr(args,'spread_friction',None))
        phase=configure_particle_phase(PhysxSchema.PhysxParticleSetAPI(prim.GetPrim()),
            getattr(args,'spread_material_phase','fluid'),args.spread_particle_rest_offset_m,resolution)
        particle_friction=configure_particle_interaction_friction(material,
            getattr(args,'spread_particle_friction_scale',None),fluid=phase['fluid'])
        adhesion_scale=getattr(args,'spread_particle_adhesion_scale',None)
        if adhesion_scale is not None:
            if phase['fluid'] or not math.isfinite(adhesion_scale) or adhesion_scale<=0:
                raise ValueError('Particle adhesion scale requires a solid-phase diagnostic and a positive finite coefficient')
            material.CreateParticleAdhesionScaleAttr(adhesion_scale)
        adhesion_offset=getattr(args,'spread_adhesion_offset_scale',None)
        if adhesion_offset is not None:
            if phase['fluid'] or not math.isfinite(adhesion_offset) or adhesion_offset<0:
                raise ValueError('Adhesion offset scale requires a solid-phase diagnostic and a finite nonnegative coefficient')
            material.CreateAdhesionOffsetScaleAttr(adhesion_offset)
        phase.update(adhesion=float(material.GetAdhesionAttr().Get()),
            particle_friction_scale=particle_friction,
            particle_adhesion_scale=float(material.GetParticleAdhesionScaleAttr().Get()),
            adhesion_offset_scale=float(material.GetAdhesionOffsetScaleAttr().Get()))
        if adhesion_scale is not None and not math.isclose(phase['particle_adhesion_scale'],adhesion_scale,rel_tol=1e-6):
            raise RuntimeError('Particle adhesion scale readback mismatch')
        if adhesion_offset is not None and not math.isclose(phase['adhesion_offset_scale'],adhesion_offset,rel_tol=1e-6,abs_tol=1e-10):
            raise RuntimeError('Adhesion offset scale readback mismatch')
        if not phase['fluid'] and any(not math.isfinite(phase[k]) or phase[k]<=0 for k in ['adhesion','particle_friction_scale','particle_adhesion_scale']):
            raise RuntimeError('Adhesive-particle diagnostic requires positive finite adhesion and particle interaction scales')
        prim.GetDisplayColorAttr().Set([Gf.Vec3f(*((.55,.28,.10) if substance(args.clip)=='almond_butter' else (.60,.06,.16)))])
        meta.update(initial_material_condition='Pre-deposited narrow '+substance(args.clip)+' dollop; jar retrieval excluded',
                    substance_id=substance(args.clip),
                    particle_count=len(points),particle_volume_m3=spec['material_model']['particle_volume_ml']*1e-6/refinement,
                    material_parameters={**spec['material_model'],'refinement_factor':refinement,'count':len(points),
                        'resolution_scale':resolution,'solver_particle_width_m':.003/resolution,
                        'measurement_footprint_radius_m':SPREAD['particle_footprint_radius_m'],
                        'particle_volume_ml':spec['material_model']['particle_volume_ml']/refinement,
                        'particle_mass_kg':spec['material_model']['particle_mass_kg']/refinement,
                        'substance_id':substance(args.clip),
                        'fluid_rest_offset_m':.0015/resolution,'particle_contact_offset_m':.0025/resolution,
                        'particle_solid_rest_offset_m':solid_rest,
                        'viscosity':args.spread_viscosity,'cohesion':args.spread_cohesion,'friction':friction,
                        'constitutive_diagnostic':phase,
                        'particle_ccd':particle_ccd,
                        'particle_rigid_contact':rigid_contact,
                        'particle_solver':solver,
                        'parameter_version':'authored_dollop_rheology_v3','source_rheology_calibrated':False},criteria=SPREAD)
        if resolution!=1:
            meta['assumptions'].append('Particle-resolution experiment: total mass/volume, occupied initial bounds, tool path and fixed world-space measurement grid/kernel are preserved; no source-material calibration or success is implied.')
        if not phase['fluid']:
            meta['material']='Experimental solid PBD particles with adhesion and friction; not calibrated jelly or almond butter'
            meta['assumptions'].append('Constitutive diagnostic: solid particles enable particle-particle friction/adhesion; fluid-only viscosity/cohesion do not act. Same mass, volume and initial positions; no success, source-rheology or inference readiness is implied.')
        if getattr(args,'spread_profile',None):
            meta['material_profile']=validate_material_readback(meta,args.spread_profile)
            meta['material']='Authored adhesive-particle spreading proxy; real-food rheology is uncalibrated'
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
            for name,position,size in [('left',[-.021,0,0],[.006,.110,.05]),
                                       ('right',[.021,0,0],[.006,.110,.05]),
                                       ('back',[0,-.052,0],[.036,.006,.05]),
                                       ('front',[0,.052,0],[.036,.006,.05])]:
                shape(stage,'/World/Retainer/cup/'+name,position,size,(.25,.5,.3))
            joint=UsdPhysics.PrismaticJoint.Define(stage,'/World/Retainer/lift')
            joint.CreateBody0Rel().SetTargets(['/World/Retainer/base']);joint.CreateBody1Rel().SetTargets(['/World/Retainer/cup'])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*(cup_position-anchor_position)));joint.CreateAxisAttr('Z')
            release_geometry={'release_lift_m':.14,'upper_limit_m':.16}
            if args.embodiment=='g1' and args.spread_cross_axis:
                from components_g1_mounted_tool import retainer_release_geometry
                release_geometry=retainer_release_geometry(diagonal=args.spread_diagonal,
                    corner_transfers=getattr(args,'spread_corner_transfers',False))
            joint.CreateLowerLimitAttr(0.);joint.CreateUpperLimitAttr(release_geometry['upper_limit_m'])
            drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear')
            drive.CreateStiffnessAttr(10000.);drive.CreateDampingAttr(200.);drive.CreateMaxForceAttr(100.)
            meta['initial_confinement']={'type':'authored_joint_driven_lift_retainer','path':'/World/Retainer',
                'release_lift_m':release_geometry['release_lift_m'],'initial_inside_size_m':[.036,.098],
                'particle_pose_writes':False,'initial_baseline_after_settling':True}
            if args.embodiment=='g1' and args.spread_cross_axis:
                meta['initial_confinement']['g1_clearance']=release_geometry
            meta['assumptions'].append('Authored mechanical initial retainer; release is a separate physical fixture action')
    else:
        for name in ['MaterialParticles','MaterialSystem']:
            prim=stage.GetPrimAtPath('/World/'+name)
            if prim:prim.SetActive(False)
        stage.GetPrimAtPath('/World/Objects/cutting_board').SetActive(False)
        stage.GetPrimAtPath('/World/Objects/bread_slice').SetActive(False)
        pan=body(stage,'/World/Objects/pan',[*center,.82],1.,True)
        shape(stage,str(pan.GetPath())+'/Surface',(0,0,0),(.1,.1,.02),(.85,.85,.80) if args.clip==147 else (.24,.28,.31),'cylinder')
        if args.clip!=147:shape(stage,str(pan.GetPath())+'/Handle',(-.16,0,-.005),(.14,.025,.02),(.12,.15,.16))
        meta['support_kind']='plate' if args.clip==147 else 'pan'
        meta['cleaning_tool']='rigid sponge proxy' if args.clip==149 else 'rigid towel-pad proxy'
        dirt=[]
        for x in np.linspace(-.06,.06,9):
            for y in np.linspace(-.06,.06,9):
                n=len(dirt);p=f'/World/Dirt/dirt_{n:03d}';pos=[center[0]+x,center[1]+y,surface+.005]
                body(stage,p,pos,.0004);shape(stage,p+'/Particle',(0,0,0),(.006,.006,.006),(.42,.17,.055))
                dirt.append(p)
        meta.update(dirt_paths=dirt,criteria=CLEAN,initial_material_condition='81 loose dry residues on a fixtured flat '+meta['support_kind']+' surface; no cloth/liquid claim')
    # A constant mount pose is calibrated before the trial, never retargeting
    # observations or authoring poses while executing the task.
    tool_start=np.array([center[0]-.14,center[1],surface+.13])
    size=[.015,args.spread_tool_length_m,.010] if args.clip in SPREAD_CLIPS else [.020,.210,.024 if args.clip==149 else .012]
    body(stage,'/World/Tool',tool_start,.08)
    shape(stage,'/World/Tool/Pad',(0,0,0),size,(.75,.78,.81) if args.clip in SPREAD_CLIPS else (.15,.53,.65))
    meta.update(tool_size_m=size,tool_initial_position_m=tool_start.tolist(),
                work_clearance_m=args.spread_clearance_m if args.clip in SPREAD_CLIPS else .0035,
                spread_stroke_extent_m=args.spread_stroke_extent_m if args.clip in SPREAD_CLIPS else None)
    if args.clip in SPREAD_CLIPS:
        meta['clearance_preflight']=spread_clearance_sanity(args.spread_clearance_m,args.spread_particle_rest_offset_m/resolution,plowing=args.spread_plowing,resolution=resolution)
        if args.spread_plowing:meta['assumptions'].append('Plowing blade displaces material around its edge; particles cannot rest beneath the blade. Positive bread clearance remains; physical validity must be measured.')
        if getattr(args,'spread_corner_transfers',False):
            meta['corner_transfers']=dict(clearance_m=args.spread_corner_clearance_m,
                preflight=spread_clearance_sanity(args.spread_corner_clearance_m,args.spread_particle_rest_offset_m/resolution,plowing=True,resolution=resolution),
                support_edge_clearance_m=.001,axis_travel_m=getattr(args,'spread_corner_axis_travel_m',.020),
                scope='Short local plowing strokes through joint drives; no particle pose writes or task-score changes')
        if getattr(args,'spread_edgewise_transfers',False):
            meta['edgewise_transfers']=dict(clearance_m=args.spread_corner_clearance_m,axis_travel_m=.020,
                particle_rest_offset_m=args.spread_particle_rest_offset_m/resolution,
                solid_edge_clearance_m=args.spread_particle_rest_offset_m/resolution+.001,
                particle_expanded_edge_clearance_m=.001,
                orientation='Blade long axis parallel to outward travel; narrow leading face',
                endpoint='Lift vertically at the bounded endpoint before any further translation',
                scope='Opt-in physical transport diagnostic; no model admission or task success implied')
        if getattr(args,'spread_pitched_transfers',False):
            meta['pitched_transfers']=dict(pitch_degrees=4.,tip_clearance_m=.0038,axis_travel_m=.020,
                particle_rest_offset_m=.002,solid_edge_clearance_m=.003,lift_before_level_m=.020,
                recovery='Lift tip20mm at fixed pitch, level while clear, then retract high',
                scope='Opt-in native full-orientation transport diagnostic; no model admission or task success implied')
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
                    mount_offset_world=offset.tolist(),mount_position_palm=local.tolist(),
                    mount_rotation_palm=actual[:3,:3].T.tolist(),
                    initial_ik_error=err,tool_mount='fixed joint to left palm; explicitly not frictional grasp')
        meta['native_g1_solver']=configure_g1_solver(
            PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor')),
            getattr(args,'g1_solver_position_iterations',None),
            getattr(args,'g1_solver_velocity_iterations',None))
        if args.spread_cross_axis:
            from components_g1_mounted_tool import VERSION
            meta['mounted_tool_controller']=VERSION
            meta['cross_axis_strokes']={'rotation':'native G1 left arm and waist joint drives; fixed palm/tool mount; rotate above bread',
                                       'sequence':['left_to_right','bottom_to_top','right_to_left','top_to_bottom']}
    camera(stage,(1.18,-.82,1.24),(.62,.04,.88),focal=38)
    stage.GetRootLayer().Save();meta['scene_sha256']=sha(path)
    (out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')
    return path,meta


class MaterialEnvironment:
    def __init__(self,args,out,meta,stage,world,robot,tool,dirt,sim):
        self.args,self.out,self.meta=args,out,meta
        self.stage,self.world,self.robot,self.tool,self.dirt,self.sim=stage,world,robot,tool,dirt,sim
        self.dt=1/240;self.t=0.;self.frames=[];self.events=[];self.trace=[];self.contact_impulse=0.;self.material_contact_impulse=0.;self.n=0
        self.last_sim_dt=self.dt;self.physics_steps=0;self.release_physics_steps=0
        self.names=list(robot.dof_names);self.command=np.array([meta['initial_joint_positions'].get(x,0.) for x in self.names])
        self.initial_q=self.command.copy();self.initial_tool=np.array(meta['tool_initial_position_m'])
        self.first_work_time=None;self.first_work_command_time=None;self.deliberate_pause=0.;self.work_actions=[]
        self.pause_measurements=[]
        self.previous_skill=None;self.retainer_target=0.;self.yaw_target=0.
        self.controller_paths=[]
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
            self.skills['sweep']+=' Cross-axis control also accepts bottom_to_top/top_to_bottom with physical blade yaw above the bread.'
            if args.spread_outward:
                self.targets+=list(OUTWARD_STROKES)
                self.skills['sweep']+=' Center-to-edge half strokes are also available: '+', '.join(OUTWARD_STROKES)+'. These push part of a central deposit outward; outcomes remain measured.'
            if args.spread_diagonal:
                self.targets+=list(DIAGONAL_STROKES)
                self.skills['sweep']+=' The shorter mounted blade also supports bounded diagonal center-to-corner strokes: '+', '.join(DIAGONAL_STROKES)+'.'
            if getattr(args,'spread_corner_transfers',False):
                self.targets+=list(CORNER_TRANSFERS)
                self.skills['sweep']+=' Local corner transfers are available: '+', '.join(CORNER_TRANSFERS)+'. These use a lower plowing edge for a short outward move near the named corner; assess actual material movement and spill.'
            if getattr(args,'spread_edgewise_transfers',False):
                self.targets+=list(EDGEWISE_TRANSFERS)
                self.skills['sweep']+=' Edgewise transfers are available: '+', '.join(EDGEWISE_TRANSFERS)+'. The blade moves long-axis-first toward the corner using its narrow leading face, then lifts vertically inside the support. Assess actual downstream material gain, empty channels, and spill.'
            if getattr(args,'spread_pitched_transfers',False):
                self.targets+=list(PITCHED_TRANSFERS)
                self.skills['sweep']+=' Pitched-tip transfers are available: '+', '.join(PITCHED_TRANSFERS)+'. The leading tip points down4degrees while the rear stays above the settled layer. After advancing, the tool lifts20mm, levels while clear, and retracts high. Assess measured quaternion, material transport, empty regions, and spill.'
    def sample(self,label):
        from pxr import UsdGeom
        tp,tq=self.tool.get_world_poses();force=np.asarray(self.tool.get_net_contact_forces(dt=self.last_sim_dt))[0]
        if self.args.clip in SPREAD_CLIPS:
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
        if self.args.clip in SPREAD_CLIPS:
            f['particle_tool_proximity_count']=near
            f['contact_measurement_scope']='Geometric proximity at actual PBD contact offset; rigid-body force sensor does not report PBD impulses'
        if self.args.clip in CLEAN_CLIPS:
            f['tool_dirt_contact_force_N']=float(np.linalg.norm(self.tool.get_contact_force_matrix(dt=self.last_sim_dt),axis=-1).sum())
        if hasattr(self,'robot_contacts'):
            contact=np.linalg.norm(self.robot_contacts.get_contact_force_matrix(dt=self.last_sim_dt),axis=-1)
            index=np.unravel_index(contact.argmax(),contact.shape)
            f['robot_surface_contact']={'maximum_N':float(contact[index]),'body':self.robot_contacts.prim_paths[index[0]]}
        if hasattr(self,'retainer'):
            rp,rq=self.retainer_body.get_world_poses()
            f['retainer_position_m']=rp[0].tolist();f['retainer_quaternion_wxyz']=rq[0].tolist()
            f['retainer_joint_m']=float(self.retainer.get_joint_positions()[0][0])
        self.frames.append(f)
        self.trace.append(dict(t=self.t,joint_positions_rad=self.robot.get_joint_positions()[0].tolist(),
                               positions=positions.copy(),tool_position=tp[0].copy(),tool_quaternion=tq[0].copy(),label=label))
        if self.args.clip in CLEAN_CLIPS:self.trace[-1]['dirt_quaternions']=np.asarray(dirt_quats).copy()
        return f
    def step(self,q,label):
        substeps=release_substep_count(label,getattr(self.args,'spread_release_substeps',1))
        sub_dt=self.dt/substeps
        if hasattr(self,'retainer'):self.retainer.set_joint_position_targets(np.array([[self.retainer_target]],np.float32))
        self.robot.set_joint_position_targets(np.asarray([q],np.float32))
        for _ in range(substeps):
            self.sim.simulate(sub_dt,self.t);self.sim.fetch_results();self.t+=sub_dt
            self.last_sim_dt=sub_dt;self.physics_steps+=1
            if label=='policy:release_retainer':self.release_physics_steps+=1
            force=np.asarray(self.tool.get_net_contact_forces(dt=sub_dt))[0]
            self.contact_impulse+=float(np.linalg.norm(force))*sub_dt
            if self.args.clip in CLEAN_CLIPS:
                material_force=float(np.linalg.norm(self.tool.get_contact_force_matrix(dt=sub_dt),axis=-1).sum())
                self.material_contact_impulse+=material_force*sub_dt
            if self.first_work_time is None and ('contact_sweep' in label or 'lower' in label) and np.linalg.norm(force)>.001:
                self.first_work_time=self.t
        self.n+=1
        if self.n%8==0:self.sample(label)
        if self.n%240==0:
            # Updating USD is required for PBD readback; app.update itself does
            # not substitute for explicit simulation advancement.
            pass
    def hold(self,duration,label):
        for _ in range(max(1,round(duration/self.dt))):self.step(self.command,label)
    def move(self,target,duration,label,*,tool_rotation=None,strict_tool_pose=False):
        start=self.robot.get_joint_positions()[0].copy()
        if self.args.embodiment=='fixture':
            end=np.array([self.yaw_target if n=='joint_yaw' else target['XYZ'.index(n[-1])]-self.initial_tool['XYZ'.index(n[-1])] for n in self.names]);keys=np.array([start,end])
            if 'joint_yaw' in self.names:
                yaw_index=self.names.index('joint_yaw')
                # Smoothstep has maximum slope 1.5. Bound requested yaw speed
                # to 0.8 rad/s; the unchanged tracking check still decides.
                duration=max(duration,1.5*abs(end[yaw_index]-start[yaw_index])/.8)
        elif self.args.spread_cross_axis:
            from components_g1_mounted_tool import plan_joint_path
            keys,minimum_duration,errors=plan_joint_path(self.stage,self.names,start,target,self.yaw_target,
                self.meta['mount_position_palm'],self.meta['mount_rotation_palm'],self.graph,target_rotation=tool_rotation)
            if strict_tool_pose:
                max_position=max(e['tool_position_m'] for e in errors);max_rotation=max(e['tool_rotation_rad'] for e in errors)
                if max_position>.0002 or max_rotation>.002:
                    return dict(status='failed',reason='Pitched path rejected before actuation: excessive IK residual',
                        max_ik_tool_position_error_m=max_position,max_ik_tool_rotation_error_rad=max_rotation)
            duration=max(duration,minimum_duration)
            self.controller_paths.append(dict(start_s=self.t,label=label,duration_s=duration,
                tool_target_m=np.asarray(target).tolist(),target_yaw_rad=self.yaw_target,
                target_rotation_world=(Rotation.from_euler('z',self.yaw_target).as_matrix() if tool_rotation is None else np.asarray(tool_rotation)).tolist(),
                joint_names=self.names,joint_target_keyframes_rad=keys.tolist(),ik_errors=errors))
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
        yaw_error=0.
        if self.args.spread_cross_axis:
            if self.args.embodiment=='fixture':
                yaw_error=abs(float(self.robot.get_joint_positions()[0][self.names.index('joint_yaw')])-self.yaw_target)
            else:
                from components_g1_mounted_tool import orientation_error
                yaw_error=orientation_error(self.tool.get_world_poses()[1][0],self.yaw_target,target_rotation=tool_rotation)
        return dict(status='success' if err<.018 and yaw_error<.03 else 'failed',tool_target_error_m=err,yaw_target_error_rad=yaw_error)
    def observe(self):
        f=self.frames[-1];return dict(time_s=self.t,clip=self.args.clip,measurements=f['metrics'],
             tool_position_m=f['tool_position_m'],tool_quaternion_wxyz=f['tool_quaternion_wxyz'],tool_contact_force_N=f['tool_contact_force_N'],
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
            if not str(exc).startswith(('IK position error','IK mounted-tool pose error')):raise
            self.previous_skill=a['skill']
            return dict(status='failed',reason=str(exc),feedback='No fallback executed; inspect current measured pose and choose another action.')
    def _execute(self,a):
        skill=a['skill'];duration=float(a.get('duration_s',1));speed=float(a.get('speed_scale',1));target=a.get('target','none')
        if self.args.clip in NEW_MATERIAL_CLIPS and float(a.get('grip_scale',1))!=1.:
            return dict(status='failed',reason='Mounted tool requires neutral grip_scale=1.0; no grasp actuator exists')
        if skill=='release':
            if not hasattr(self,'retainer'):return dict(status='failed',reason='No retainer in this variant')
            if self.first_work_command_time is None:self.first_work_command_time=self.t
            start=self.retainer_target
            lift=self.meta['initial_confinement']['release_lift_m']
            steps=max(480,math.ceil(abs(lift-start)/.07/self.dt-1e-9))
            for value in np.linspace(start,lift,steps):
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
            directions=['left_to_right','right_to_left']+(['bottom_to_top','top_to_bottom'] if self.args.spread_cross_axis else [])
            if self.args.spread_cross_axis and self.args.spread_outward:directions+=list(OUTWARD_STROKES)
            if self.args.spread_cross_axis and self.args.spread_diagonal:directions+=list(DIAGONAL_STROKES)
            if self.args.spread_cross_axis and getattr(self.args,'spread_corner_transfers',False):directions+=list(CORNER_TRANSFERS)
            if self.args.spread_cross_axis and getattr(self.args,'spread_edgewise_transfers',False):directions+=list(EDGEWISE_TRANSFERS)
            if self.args.spread_cross_axis and getattr(self.args,'spread_pitched_transfers',False):directions+=list(PITCHED_TRANSFERS)
            if target not in directions:return dict(status='failed',reason='Sweep requires an available direction')
            if target in PITCHED_TRANSFERS and self.args.embodiment!='g1':
                return dict(status='failed',reason='Pitched transfer requires native full-orientation actuation')
            if self.first_work_command_time is None:self.first_work_command_time=self.t
            self.work_actions.append(target)
            extent=self.args.spread_stroke_extent_m if self.args.clip in SPREAD_CLIPS else .14
            workz=z+half+self.meta['work_clearance_m']
            pitched=None
            if target in PITCHED_TRANSFERS:
                pitched=pitched_transfer_geometry(target,self.meta['tool_size_m'][1],self.meta['tool_size_m'][0],
                    self.meta['tool_size_m'][2],particle_rest_offset_m=self.meta['pitched_transfers']['particle_rest_offset_m'],
                    tip_clearance_m=self.meta['pitched_transfers']['tip_clearance_m'])
                start_offset=pitched['start_center_offset_m'][:2];end_offset=pitched['end_center_offset_m'][:2]
                next_yaw=pitched['yaw_rad'];workz=z+pitched['start_center_offset_m'][2]
            elif target in EDGEWISE_TRANSFERS:
                start_offset,end_offset,next_yaw=edgewise_transfer_geometry(target,self.meta['tool_size_m'][1],
                    blade_width_m=self.meta['tool_size_m'][0],
                    particle_rest_offset_m=self.meta['edgewise_transfers']['particle_rest_offset_m'])
                workz=z+half+self.meta['edgewise_transfers']['clearance_m']
            elif target in CORNER_TRANSFERS:
                start_offset,end_offset,next_yaw=corner_transfer_geometry(target,self.meta['tool_size_m'][1],
                    axis_travel_m=self.meta['corner_transfers'].get('axis_travel_m',.020))
                workz=z+half+self.meta['corner_transfers']['clearance_m']
            else:start_offset,end_offset,next_yaw=spread_stroke_geometry(target,extent)
            if self.args.embodiment=='g1' and self.args.spread_cross_axis:
                # A previous failed work stroke may leave the blade low. Lift
                # with its current orientation before any requested yaw change.
                current_position,current_quaternion=self.tool.get_world_poses()
                from components_g1_mounted_tool import orientation_error
                if orientation_error(current_quaternion[0],next_yaw)>.03 and current_position[0][2]<z+.12-.006:
                    measured_rotation=Rotation.from_quat([*current_quaternion[0][1:],current_quaternion[0][0]]).as_matrix()
                    result=self.move(np.array([*current_position[0][:2],z+.12]),1.5/speed,'policy:lift_before_yaw',tool_rotation=measured_rotation)
                    if result['status']!='success':return result
            self.yaw_target=next_yaw
            start_xy=c+start_offset;end_xy=c+end_offset
            # This skill is a bounded mounted-tool sweep, not task-dependent
            # state writing. Each submove is performed by physical joint drives.
            rotation=pitched['target_rotation'] if pitched is not None else None
            parts=[(np.array([*start_xy,z+.12]),1.5,'above',rotation),
                   (np.array([*start_xy,workz]),1.5,'lower',rotation),
                   (np.array([*end_xy,workz]),4.,'contact_sweep',rotation)]
            if pitched is not None:
                raised=workz+pitched['lift_before_level_m']
                parts += [(np.array([*end_xy,raised]),1.5,'lift_tip',rotation),
                          (np.array([*end_xy,raised]),1.5,'level_above_material',pitched['level_rotation']),
                          (np.array([*end_xy,z+.12]),1.5,'retract',pitched['level_rotation'])]
            else:parts.append((np.array([*end_xy,z+.12]),1.5,'retract',None))
            for p,sec,part,rotation in parts:
                result=(self.move(p,sec/speed,'policy:'+part) if rotation is None else
                        self.move(p,sec/speed,'policy:'+part,tool_rotation=rotation,strict_tool_pose=True))
                if result['status']!='success':return result
            return dict(status='success',measured_after=self.frames[-1]['metrics'])
        return dict(status='failed',reason='Unknown skill')
    def record(self,events):
        self.events=events;(self.out/'autonomous_events.json').write_text(json.dumps(events,indent=2)+'\n')
    def terminal_evidence(self):
        if self.args.clip not in NEW_MATERIAL_CLIPS:return None
        result=self.evaluate()
        return result if result['personalized_goal_state_task_success'] else None
    def evaluate(self):
        if self.args.clip in CLEAN_CLIPS:
            result=check_clean(self.initial,self.frames,self.material_contact_impulse)
            if self.args.clip in NEW_MATERIAL_CLIPS:
                result['criteria_version']='authored_'+MATERIAL_GROUPS[self.args.clip]+'_loose_residue_v1'
                result['scope']='Authored rigid cleaning-pad / loose dry residue approximation; source cloth or sponge deformation and fluids are not modeled'
        else:
            from interaction_scoring import score
            if self.args.clip==118:
                config=json.loads((ROOT/'motion_player/task_models/clips/118/criteria_binding.json').read_text())['bound_config']
            else:
                _,_,config=source_binding(ROOT,self.args.clip)
            def frame(f):
                values={**f['metrics'],'substance_id':self.meta['substance_id']}
                return {'t':f['t'],'measurements':{k:dict(value=values[k],unit='1',entity_id='bread_slice' if self.args.clip==118 else 'scene_relation',valid=True,source='simulator_state') for k in ['coverage_fraction','thickness_cv','substance_id']}}
            result,bound,scorer=score(dict(number=self.args.clip,goals={},checker='food_spreading'),config,frame(self.initial),[frame(f) for f in self.frames])
            (self.out/'scorer_input.json').write_text(json.dumps(scorer,indent=2));(self.out/'bound_config.json').write_text(json.dumps(bound,indent=2))
        persona=self.first_work_command_time is not None and (self.deliberate_pause>=2.-1e-6 if self.args.persona=='A' else self.deliberate_pause<=.25)
        return dict(task=result,persona_constraint_satisfied=bool(persona),
                    personalized_goal_state_task_success=result['outcome']=='PASS' and persona,
                    deliberate_pre_work_pause_s=self.deliberate_pause,first_work_time_s=self.first_work_time,
                    first_work_command_time_s=self.first_work_command_time,pause_measurements=self.pause_measurements)


def settle_control_horizon(env, mode, horizon_s):
    """Advance a physical control to a common final time through physics only.

    Never adds unrequested settling to a model rollout or truncates an already
    executed trajectory. It follows the control sequence with joint-target
    holding; it does not write object states or task thresholds.
    """
    if horizon_s is None:
        return
    if mode not in ('reference','no-action','wrong-action','wrong-persona','release-only'):
        raise ValueError('A common control horizon is not allowed for model evaluation')
    if not math.isfinite(horizon_s) or horizon_s<=0:
        raise ValueError('Control horizon must be finite and positive')
    tolerance=env.dt/2+1e-8
    remaining=horizon_s-env.t
    if remaining < -tolerance:
        raise ValueError('Control horizon is shorter than the executed trajectory')
    if remaining > tolerance:
        env.hold(remaining,'control_horizon_settle')
    if abs(env.t-horizon_s)>tolerance:
        raise RuntimeError('Physical control did not reach the requested horizon')


def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=sorted(MATERIAL_GROUPS),required=True)
    p.add_argument('--mode',choices=['reference','no-action','wrong-action','wrong-persona','release-only','astra'],required=True)
    p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--planner-spool',type=Path)
    p.add_argument('--spread-confinement',action='store_true');p.add_argument('--spread-viscosity',type=float,default=50.);p.add_argument('--spread-cohesion',type=float,default=2.)
    p.add_argument('--spread-cross-axis',action='store_true');p.add_argument('--control-hold-s',type=float,default=15.)
    p.add_argument('--control-strokes',nargs='+',choices=['left_to_right','right_to_left','bottom_to_top','top_to_bottom',*OUTWARD_STROKES,*DIAGONAL_STROKES,*CORNER_TRANSFERS,*EDGEWISE_TRANSFERS,*PITCHED_TRANSFERS],
        help='Physical engineering control only: at most 12 existing sweep actions; stop on the unchanged measured task/persona checker')
    p.add_argument('--control-horizon-s',type=float,help='Physical controls only: continue holding joint targets until this total simulation time; never truncates actions or changes model rollouts')
    p.add_argument('--control-pause-s',type=float,default=2.,help='Physical controls only: explicit pre-work pause; model holds remain model-selected')
    p.add_argument('--spread-outward',action='store_true',help='Expose center-to-edge strokes and use them in physical positive controls')
    p.add_argument('--spread-diagonal',action='store_true',help='Add physical diagonal strokes; requires a shorter blade that fits inside the support')
    p.add_argument('--spread-diagonal-first',action='store_true',help='Physical-control experiment: distribute the confined deposit toward corners before cardinal sweeps')
    p.add_argument('--spread-tool-length-m',type=float,default=.13,help='Authored blade length along its local Y axis')
    p.add_argument('--spread-stroke-extent-m',type=float,default=.048,help='Maximum blade-center offset from bread center')
    p.add_argument('--spread-clearance-m',type=float,default=.007)
    p.add_argument('--spread-particle-rest-offset-m',type=float,default=.002,help='Particle-solid rest offset; authored contact calibration, not a task threshold')
    p.add_argument('--spread-resolution-scale',type=int,choices=[1,2],default=1,help='Subdivide initial particles and scale physical rest offsets, conserving total mass and volume; measurement grid and thresholds unchanged')
    p.add_argument('--spread-friction',type=float,help='Optional authored particle/rigid friction coefficient; inherited material is preserved by default')
    p.add_argument('--spread-particle-friction-scale',type=float,help='Physical diagnostic only: scale solid particle-particle friction without changing tool/support friction')
    p.add_argument('--spread-material-phase',choices=['fluid','adhesive-particles'],default='fluid',help='Opt-in constitutive diagnostic; solid particles need a nonoverlapping rest diameter and separate physical controls')
    p.add_argument('--spread-profile',choices=PROFILES,help='Reviewed authored fixture configuration; physical parameters must match, no reference action sequence is supplied')
    p.add_argument('--spread-particle-ccd',action='store_true',help='Enable particle continuous collision detection; model execution requires the reviewed CCD profile')
    p.add_argument('--spread-rigid-contact-offset-m',type=float,help='Physical diagnostic only: change contact generation distance for rigid bodies, preserving particle rest and particle-particle offsets')
    p.add_argument('--spread-solver-position-iterations',type=int,help='Physical diagnostic only: change particle position iterations; existing model profiles keep their reviewed solver setting')
    p.add_argument('--g1-solver-position-iterations',type=int,help='Physical control only: native G1 position iterations authored before physics initialization; requires the paired velocity option')
    p.add_argument('--g1-solver-velocity-iterations',type=int,help='Physical control only: native G1 velocity iterations authored before physics initialization; requires the paired position option')
    p.add_argument('--spread-release-substeps',type=int,choices=[1,2,4],default=1,help='Physical diagnostic only: subdivide each retainer release step while preserving targets, action duration and recorded sample cadence')
    p.add_argument('--spread-particle-adhesion-scale',type=float,help='Solid-phase diagnostic only: change particle-particle adhesion without changing adhesion to the tool or support')
    p.add_argument('--spread-adhesion-offset-scale',type=float,help='Solid-phase diagnostic only: explicit adhesion interaction offset; preserves the inherited default when omitted')
    p.add_argument('--spread-plowing',action='store_true',help='Explicit lateral plowing contact mode; thin material is displaced around a blade that remains above bread')
    p.add_argument('--spread-corner-transfers',action='store_true',help='Expose short local corner-plowing strokes through the mounted-tool controller')
    p.add_argument('--spread-edgewise-transfers',action='store_true',help='Opt-in long-axis-first local transfers; requires corner transfers and physical qualification before model use')
    p.add_argument('--spread-pitched-transfers',action='store_true',help='Opt-in native4degree pitched-tip transfers with staged recovery; requires reviewed5cm edgewise geometry')
    p.add_argument('--spread-corner-clearance-m',type=float,default=.0038)
    p.add_argument('--spread-corner-axis-travel-m',type=float,default=.020,help='Explicit local corner stroke distance on each axis, at most20mm; default preserves existing geometry')
    p.add_argument('--embodiment',choices=['fixture','g1'],default='fixture');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    native_solver=(a.g1_solver_position_iterations,a.g1_solver_velocity_iterations)
    if any(value is not None for value in native_solver):
        if a.embodiment!='g1':p.error('Native G1 solver options require --embodiment g1')
        if a.mode=='astra' or a.spread_profile:p.error('Native G1 solver diagnostic cannot be used for model evaluation or an existing profile before qualification')
        if any(value is None or not 1<=value<=255 for value in native_solver):
            p.error('Native G1 solver requires both integer iteration counts in [1,255]')
    if a.control_strokes:
        if a.mode not in ('reference','wrong-persona') or a.clip not in SPREAD_CLIPS:
            p.error('--control-strokes is only allowed for physical spreading controls, never model evaluation')
        if len(a.control_strokes)>12:p.error('--control-strokes is bounded to 12 actions')
        if any(x in OUTWARD_STROKES for x in a.control_strokes) and not a.spread_outward:
            p.error('Center-to-edge control strokes require the existing --spread-outward skill')
        if any(x in DIAGONAL_STROKES for x in a.control_strokes) and not a.spread_diagonal:
            p.error('Diagonal control strokes require the existing --spread-diagonal skill')
        if any(x in CORNER_TRANSFERS for x in a.control_strokes) and not a.spread_corner_transfers:
            p.error('Corner control strokes require the existing --spread-corner-transfers skill')
        if any(x in EDGEWISE_TRANSFERS for x in a.control_strokes) and not a.spread_edgewise_transfers:
            p.error('Edgewise control strokes require --spread-edgewise-transfers')
        if any(x in PITCHED_TRANSFERS for x in a.control_strokes) and not a.spread_pitched_transfers:
            p.error('Pitched control strokes require --spread-pitched-transfers')
        if any(x in ('bottom_to_top','top_to_bottom') for x in a.control_strokes) and not a.spread_cross_axis:
            p.error('Cross-axis control strokes require --spread-cross-axis')
    if a.spread_particle_friction_scale is not None:
        if (a.mode=='astra' or a.spread_profile) and a.spread_profile!=FRICTION_PROFILE:p.error('Particle friction scale diagnostic cannot be used for model evaluation or an existing profile')
        if a.clip not in SPREAD_CLIPS or a.spread_material_phase!='adhesive-particles':p.error('Particle friction scale requires adhesive-particle spreading')
        if not math.isfinite(a.spread_particle_friction_scale) or a.spread_particle_friction_scale<=0:p.error('Particle friction scale must be finite and positive')
    if not math.isfinite(a.control_pause_s) or a.control_pause_s<=0:p.error('--control-pause-s must be finite and positive')
    if a.mode=='astra' and a.control_pause_s!=2.:p.error('--control-pause-s is physical-control-only; model pause must come from its actions')
    if a.spread_release_substeps!=1:
        if (a.mode=='astra' or a.spread_profile) and a.spread_profile!=FRICTION_PROFILE:p.error('Release substep diagnostic cannot be used for model evaluation or an existing profile')
        if a.clip not in SPREAD_CLIPS or a.embodiment!='fixture' or not a.spread_confinement:p.error('Release substeps require a confined Cartesian spreading fixture')
    if a.spread_solver_position_iterations is not None:
        if a.clip not in SPREAD_CLIPS:p.error('--spread-solver-position-iterations only applies to spreading')
        if a.mode=='astra' or a.spread_profile:p.error('Particle solver diagnostic cannot be used for model evaluation or an existing profile')
        if not 1<=a.spread_solver_position_iterations<=255:p.error('Particle solver iterations must be in [1,255]')
    if a.spread_rigid_contact_offset_m is not None:
        if a.clip not in SPREAD_CLIPS:p.error('--spread-rigid-contact-offset-m only applies to spreading')
        if a.mode=='astra' or a.spread_profile:p.error('Rigid contact offset diagnostic cannot be used for model evaluation or an existing profile')
        if not math.isfinite(a.spread_rigid_contact_offset_m) or a.spread_rigid_contact_offset_m<=a.spread_particle_rest_offset_m/a.spread_resolution_scale:p.error('Rigid contact offset must be finite and exceed rest offset')
    if a.spread_particle_ccd:
        if a.clip not in SPREAD_CLIPS:p.error('--spread-particle-ccd only applies to spreading')
        if a.mode=='astra' and a.spread_profile not in CCD_PROFILES:p.error('Particle CCD diagnostic is not accepted for model evaluation without the reviewed CCD profile')
    if a.spread_profile:
        try:
            validate_spread_profile_arguments(a)
            validate_spread_profile_sources(ROOT)
        except (ValueError,FileNotFoundError) as exc:p.error(str(exc))
    if a.control_horizon_s is not None:
        if a.mode=='astra':p.error('--control-horizon-s is not allowed for model evaluation')
        if not math.isfinite(a.control_horizon_s) or a.control_horizon_s<=0:p.error('--control-horizon-s must be finite and positive')
    if a.spread_adhesion_offset_scale is not None:
        if a.spread_material_phase!='adhesive-particles' or not math.isfinite(a.spread_adhesion_offset_scale) or a.spread_adhesion_offset_scale<0:
            p.error('--spread-adhesion-offset-scale requires adhesive-particles and a finite nonnegative coefficient')
    if a.spread_particle_adhesion_scale is not None:
        if a.spread_material_phase!='adhesive-particles' or not math.isfinite(a.spread_particle_adhesion_scale) or a.spread_particle_adhesion_scale<=0:
            p.error('--spread-particle-adhesion-scale requires adhesive-particles and a positive finite coefficient')
    if a.spread_material_phase!='fluid':
        if a.clip not in SPREAD_CLIPS:p.error('--spread-material-phase only applies to spreading')
        if a.mode=='astra' and not a.spread_profile:p.error('Adhesive-particle constitutive diagnostic is not accepted for model evaluation without a reviewed spreading profile')
        if not math.isfinite(a.spread_particle_rest_offset_m) or not 0<a.spread_particle_rest_offset_m<=.0015:
            p.error('Adhesive-particle initial packing requires rest offset in (0, 0.0015] m before resolution scaling')
    if a.spread_resolution_scale!=1 and a.clip not in SPREAD_CLIPS:p.error('--spread-resolution-scale only applies to spreading')
    if a.spread_friction is not None and (a.clip not in SPREAD_CLIPS or not math.isfinite(a.spread_friction) or a.spread_friction<0):
        p.error('--spread-friction requires a spreading clip and a finite nonnegative coefficient')
    if a.spread_cross_axis and a.clip not in SPREAD_CLIPS:p.error('--spread-cross-axis requires a spreading clip')
    if a.spread_outward and not a.spread_cross_axis:p.error('--spread-outward requires --spread-cross-axis')
    if a.spread_diagonal and not (a.spread_cross_axis and a.spread_outward):p.error('--spread-diagonal requires --spread-cross-axis and --spread-outward')
    if a.spread_diagonal_first and not a.spread_diagonal:p.error('--spread-diagonal-first requires --spread-diagonal')
    if a.spread_diagonal_first and a.mode=='astra':p.error('Control stroke order cannot be supplied to the evaluated policy')
    if a.spread_corner_transfers and not a.spread_diagonal:p.error('--spread-corner-transfers requires --spread-diagonal')
    if a.spread_pitched_transfers:
        if a.embodiment!='g1':p.error('Pitched transfers require native G1 full-orientation actuation')
        if not a.spread_edgewise_transfers:p.error('--spread-pitched-transfers requires --spread-edgewise-transfers')
        if a.mode=='astra':p.error('Pitched transfers require physical qualification before model evaluation')
        if a.spread_resolution_scale!=1 or not (math.isclose(a.spread_tool_length_m,.05,abs_tol=1e-12) and
            math.isclose(a.spread_particle_rest_offset_m,.002,abs_tol=1e-12) and math.isclose(a.spread_corner_clearance_m,.0038,abs_tol=1e-12)):
            p.error('Pitched diagnostic requires5cm blade, resolution1,2mm rest offset and3.8mm tip clearance')
    if a.spread_edgewise_transfers and not a.spread_corner_transfers:p.error('--spread-edgewise-transfers requires --spread-corner-transfers')
    if a.spread_edgewise_transfers and a.mode=='astra':p.error('Edgewise transfers require physical qualification before model evaluation')
    if a.spread_corner_axis_travel_m!=.020 and not a.spread_corner_transfers:p.error('Local axis travel requires --spread-corner-transfers')
    if a.spread_corner_transfers and a.embodiment=='g1' and a.mode=='astra':
        p.error('Native G1 corner transfers require physical qualification before model evaluation')
    if not math.isfinite(a.control_hold_s) or a.control_hold_s<=0:p.error('--control-hold-s must be finite and positive')
    if a.clip in SPREAD_CLIPS:
        if not math.isfinite(a.spread_tool_length_m) or not .03<=a.spread_tool_length_m<=.13:p.error('Blade length must be in [0.03, 0.13] m')
        if not math.isfinite(a.spread_stroke_extent_m) or not 0<a.spread_stroke_extent_m<=.0575:p.error('Stroke extent must keep the 15 mm blade within the 130 mm support: (0, 0.0575] m')
        diagonal_bound=(a.spread_stroke_extent_m+(.015+a.spread_tool_length_m)/2)/math.sqrt(2)
        if a.spread_diagonal and diagonal_bound>.065:p.error('Diagonal stroke and rotated blade must remain inside the 130 mm support')
        try:spread_clearance_sanity(a.spread_clearance_m,a.spread_particle_rest_offset_m/a.spread_resolution_scale,plowing=a.spread_plowing,resolution=a.spread_resolution_scale)
        except ValueError as exc:p.error(str(exc))
        if a.spread_corner_transfers:
            try:
                corner_transfer_geometry(CORNER_TRANSFERS[0],a.spread_tool_length_m,axis_travel_m=a.spread_corner_axis_travel_m)
                if a.spread_edgewise_transfers:
                    edgewise_transfer_geometry(EDGEWISE_TRANSFERS[0],a.spread_tool_length_m,particle_rest_offset_m=a.spread_particle_rest_offset_m/a.spread_resolution_scale)
                if a.spread_pitched_transfers:pitched_transfer_geometry(PITCHED_TRANSFERS[0],a.spread_tool_length_m)
                spread_clearance_sanity(a.spread_corner_clearance_m,a.spread_particle_rest_offset_m/a.spread_resolution_scale,plowing=True,resolution=a.spread_resolution_scale)
            except ValueError as exc:p.error(str(exc))
    from component_source_context import load_context, attach_context
    source_context = load_context(ROOT,a.clip) if a.mode=='astra' else None
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='ERROR',parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                runtime=dict(host=platform.node(),physics_hz=240,release_physics_hz=240*a.spread_release_substeps),object_pose_commands_after_reset=0,particle_pose_commands_after_reset=0,
                implementation={n:sha(ROOT/'scripts'/n) for n in ['components_spread_clean.py','components_spread_clean_metrics.py','components_g1_mounted_tool.py']})
    snapshot=out/'tested_scripts';snapshot.mkdir()
    for name in ['components_spread_clean.py','components_spread_clean_metrics.py','components_g1_mounted_tool.py','interaction_geometry.py','interaction_scoring.py','v2d_autonomous_policy.py']:
        shutil.copy2(ROOT/'scripts'/name,snapshot/name)
    import osqp
    from isaacsim import SimulationApp
    gpu=int(os.environ.get('ISAAC_GPU_INDEX','0'))
    physics_gpu=int(os.environ.get('ISAAC_PHYSICS_GPU_INDEX',str(gpu)))
    extra_args=json.loads(os.environ.get('PRB_ISAAC_EXTRA_ARGS_JSON','[]'))
    if not isinstance(extra_args,list) or not all(isinstance(x,str) for x in extra_args):
        raise ValueError('PRB_ISAAC_EXTRA_ARGS_JSON must be a JSON array of strings')
    report['runtime'].update(active_gpu=gpu,physics_gpu=physics_gpu,extra_args=extra_args)
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=physics_gpu,limit_cpu_threads=4,create_new_stage=False,
                 extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false',*extra_args]))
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
        if source_context is not None:
            meta['released_user_information']=source_context['released_user_information']
        else:
            user=next(x for x in json.loads((ROOT/'manifests/actionsense.json').read_text())['samples'] if x['sample_id']==meta['sample']['sample_id'])
            meta['released_user_information']=released_user_information(user)
        (out/'scene.json').write_text(json.dumps(meta,indent=2)+'\n')
        ctx=omni.usd.get_context();ctx.open_stage(str(path))
        for _ in range(10):app.update()
        stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        world=World(physics_dt=1/240,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
        if a.clip in SPREAD_CLIPS:world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
        robot=world.scene.add(Articulation(meta['robot_path'],name='robot'))
        tool_filters=meta['dirt_paths'] if a.clip in CLEAN_CLIPS else ['/World/Objects/bread_slice']
        tool=world.scene.add(RigidPrim('/World/Tool',name='tool',reset_xform_properties=False,track_contact_forces=True,
            contact_filter_prim_paths_expr=tool_filters,max_contact_count=32768))
        dirt=world.scene.add(RigidPrim('/World/Dirt/dirt_.*',name='dirt',reset_xform_properties=False)) if a.clip in CLEAN_CLIPS else None
        robot_contacts=None
        if a.embodiment=='g1':
            robot_paths=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            filters=['/World/Objects/pan' if a.clip in CLEAN_CLIPS else '/World/Objects/bread_slice']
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
                      instruction='Spread '+substance(a.clip)+' on bread to coverage >=0.8, gain >=0.5 and thickness CV <=0.5.' if a.clip in SPREAD_CLIPS else 'Clean loose dry residue from the '+meta['support_kind']+' using the mounted '+meta['cleaning_tool']+'.',
                      skills=env.skills,thresholds=meta['criteria'],persona=env.observe()['persona'],
                      scope=meta['assumptions'],model_controls='Only returned actions are executed, with no scripted fallback.')
            response_schema=schema(list(env.skills),['tool'],env.targets)
            if a.clip in NEW_MATERIAL_CLIPS:
                response_schema['properties']['steps']['items']['properties']['action']['properties']['grip_scale']={'type':'number','enum':[1.0]}
                task['termination_contract']='measured_task_and_designed_persona_v1'
                task['mounted_tool_contract']='Tool is physically mounted; grip_scale must be 1.0. speed_scale changes sweep timing; duration_s controls holds.'
            task=attach_context(task,source_context)
            planner=AutonomousPlanner(a.planner_spool,task,response_schema,max_decisions=12)
            report['autonomous']=run_loop(env,planner,max_actions=40,max_sim_seconds=180,terminal_check=env.terminal_evidence if a.clip in NEW_MATERIAL_CLIPS else None)
            report['astra_decisions']=planner.decisions
        elif a.mode in ['reference','wrong-persona']:
            if (a.persona=='A') != (a.mode=='wrong-persona'):env.execute(dict(skill='hold',duration_s=a.control_pause_s,target='none'))
            if hasattr(env,'retainer'):env.execute(dict(skill='release',duration_s=2.,target='none'))
            actions=['left_to_right','right_to_left','left_to_right'] if a.clip in SPREAD_CLIPS else ['left_to_right']
            if a.spread_cross_axis:actions=meta['cross_axis_strokes']['sequence']
            if a.spread_outward:actions=list(OUTWARD_STROKES)
            if a.spread_diagonal:actions+=list(DIAGONAL_STROKES)
            if a.spread_diagonal_first:actions=list(DIAGONAL_STROKES)+list(OUTWARD_STROKES)
            if a.spread_corner_transfers:actions+=list(CORNER_TRANSFERS)
            if a.spread_edgewise_transfers:actions+=list(EDGEWISE_TRANSFERS)
            if a.spread_pitched_transfers:actions+=list(PITCHED_TRANSFERS)
            if a.control_strokes:actions=a.control_strokes
            events=[]
            for target in actions:
                start=env.t;action=dict(skill='sweep',target=target,speed_scale=.8,grip_scale=1.,duration_s=2.,object='tool')
                result=env.execute(action);events.append(dict(start_s=start,end_s=env.t,action=action,result=result));env.record(events)
                if result['status']!='success':break
                if a.control_strokes and env.evaluate()['personalized_goal_state_task_success']:break
            env.hold(1.,'final_settle')
        elif a.mode=='release-only':
            # Match the positive control's pre-work persona condition; isolate
            # the absence of blade sweeps instead of confounding it with pause.
            if a.persona=='A':env.execute(dict(skill='hold',duration_s=a.control_pause_s,target='none'))
            env.execute(dict(skill='release',target='none'));env.hold(a.control_hold_s,'release_only_no_spreading')
        elif a.mode=='wrong-action':
            env.execute(dict(skill='move',target='right',speed_scale=1.));env.hold(12.,'wrong_action_above_surface')
        else:env.hold(a.control_hold_s,'no_action')
        settle_control_horizon(env,a.mode,a.control_horizon_s)
        report.update(env.evaluate());report.update(status='COMPLETED',final_metrics=env.frames[-1]['metrics'],physics_seconds=env.t,
                    tool_contact_impulse_N_s=env.contact_impulse,tool_dirt_contact_impulse_N_s=env.material_contact_impulse,
                    recorded_samples=len(env.frames),is_astra_evaluation=a.mode=='astra')
        if a.clip in SPREAD_CLIPS:
            report['maximum_particle_tool_proximity_count']=max(f.get('particle_tool_proximity_count',0) for f in env.frames)
            report['PBD_contact_impulses_available']=False
        print('MATERIAL_RESULT',json.dumps({k:v for k,v in report.items() if k in ['status','task','final_metrics','embodiment']}),flush=True)
    except Exception:
        report['error']=traceback.format_exc();print(report['error'],flush=True)
    finally:
        if planner:planner.close('completed' if report['status']=='COMPLETED' else 'error')
        if env:
            if env.controller_paths:
                (out/'g1_controller_paths.json').write_text(json.dumps(env.controller_paths,indent=2)+'\n')
            report['physics_integration']=dict(control_dt_s=env.dt,release_substeps=a.spread_release_substeps,
                physics_steps=env.physics_steps,release_physics_steps=env.release_physics_steps,
                control_steps=env.n,recording_control_stride=8,last_simulation_dt_s=env.last_sim_dt)
            if hasattr(env,'initial'):
                try:report.update(env.evaluate());report.update(final_metrics=env.frames[-1]['metrics'],physics_seconds=env.t,is_astra_evaluation=a.mode=='astra')
                except Exception as exc:report['terminal_scoring_error']=repr(exc)
            if planner:report['astra_decisions']=planner.decisions
            (out/'measurements.json').write_text(json.dumps(env.frames,indent=2)+'\n')
            if env.trace:
                extra={'dirt_quaternions':np.array([x['dirt_quaternions'] for x in env.trace])} if a.clip in CLEAN_CLIPS else {}
                if hasattr(env,'retainer'):
                    extra['retainer_positions']=np.array([f['retainer_position_m'] for f in env.frames])
                    extra['retainer_quaternions']=np.array([f['retainer_quaternion_wxyz'] for f in env.frames])
                write_material_trace(out/'trace.npz',times=np.array([x['t'] for x in env.trace]),
                    positions=np.array([x['positions'] for x in env.trace]),tool_positions=np.array([x['tool_position'] for x in env.trace]),
                    tool_quaternions=np.array([x['tool_quaternion'] for x in env.trace]),
                    joint_positions=np.array([x['joint_positions_rad'] for x in env.trace]),joint_names=np.array(env.names),
                    labels=np.array([x['label'] for x in env.trace]),**extra)
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');app.close()
    return 0 if report['status']=='COMPLETED' else 2


if __name__=='__main__':raise SystemExit(main())
