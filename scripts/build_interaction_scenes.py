"""Build explicit scene adaptations for the 18 available object-task clips.

Source motion is immutable. New scene placement, EE mapping and screw model are
assumptions stored in each scene.json; none is claimed to reconstruct source RGB.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from motion_player import ensure_bundle
from motion_criteria import show_criteria
from interaction_geometry import joint_graph,forward_kinematics,author_pose,collision_boxes,support_clearance,jar_grasp_pose,calibrate_gripper
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'motion_player/interaction'
NUMBERS = [116,119,154,177,196,197,601,602,603,604,611,612,613,614,615,616,617,618]
ASSET = ROOT / 'supply_rack/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd'


def xform(stage, path, pos=(0,0,0), q=(1,0,0,0)):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    obj.AddOrientOp().Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
    return obj


def body(stage,path,pos,mass,kinematic=False,q=(1,0,0,0)):
    obj=xform(stage,path,pos,q)
    api=UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
    api.CreateKinematicEnabledAttr(kinematic)
    UsdPhysics.MassAPI.Apply(obj.GetPrim()).CreateMassAttr(mass)
    obj.GetPrim().CreateAttribute('physxRigidBody:enableCCD',Sdf.ValueTypeNames.Bool).Set(not kinematic)
    obj.GetPrim().CreateAttribute('physxRigidBody:solverPositionIterationCount',Sdf.ValueTypeNames.Int).Set(16)
    obj.GetPrim().AddAppliedSchema('PhysxRigidBodyAPI')
    return obj


def shape(stage,path,pos,size,color,kind='box',collision=True):
    if kind=='box':
        obj=UsdGeom.Cube.Define(stage,path);obj.CreateSizeAttr(1.)
        obj.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
    else:
        obj=UsdGeom.Cylinder.Define(stage,path);obj.CreateRadiusAttr(float(size[0]));obj.CreateHeightAttr(float(size[2]));obj.CreateAxisAttr('Z')
    obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
    # Translation must precede scale, otherwise local translations are scaled.
    ops=obj.GetOrderedXformOps();obj.SetXformOpOrder(sorted(ops,key=lambda op:0 if op.GetOpType()==UsdGeom.XformOp.TypeTranslate else 1))
    obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath('/World/Friction')),UsdShade.Tokens.weakerThanDescendants,'physics')
    return obj


def build(number,index,criteria):
    row=index['samples'][number-1];record=criteria['samples'][row['key']]
    folder=OUT / f'{number:03d}';folder.mkdir(parents=True,exist_ok=True)
    bundle=ensure_bundle(row,index['commit'])
    metadata=json.loads((bundle/row['playback']['metadata']).read_text(encoding='utf-8'))
    meta=next(x for x in metadata['samples'] if x['key']==row['key']) if 'samples' in metadata else metadata
    with np.load(bundle/meta['motion'],allow_pickle=False) as raw:
        arrays={k:raw[k].copy() for k in raw.files}
    np.savez_compressed(folder/'motion.npz',**arrays)
    show_criteria(row,folder)
    (folder/'initial.usda').unlink(missing_ok=True)
    stage=Usd.Stage.CreateNew(str(folder/'initial.usda'))
    stage.SetDefaultPrim(xform(stage,'/World').GetPrim());UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1)
    stage.SetTimeCodesPerSecond(120)
    scene=UsdPhysics.Scene.Define(stage,'/World/Physics');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().AddAppliedSchema('PhysxSceneAPI')
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond',Sdf.ValueTypeNames.Int).Set(120)
    scene.GetPrim().CreateAttribute('physxScene:enableCCD',Sdf.ValueTypeNames.Bool).Set(True)
    mat=UsdShade.Material.Define(stage,'/World/Friction');material=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    material.CreateStaticFrictionAttr(.8);material.CreateDynamicFrictionAttr(.6);material.CreateRestitutionAttr(0.)
    UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(1800)
    shape(stage,'/World/Floor',(0,0,-.05),(8,8,.1),(.75,.78,.79))
    rp=(arrays['root_position_m'][0] if 'root_position_m' in arrays else arrays['g1_positions_m'][0,0]).copy()
    rq=arrays['root_quaternion_wxyz'][0] if 'root_quaternion_wxyz' in arrays else arrays['g1_quaternions_wxyz'][0,0]
    source_rq=np.asarray(rq,dtype=float).copy()
    base_rotation=Rotation.from_quat([*rq[1:],rq[0]])
    heading=math.atan2(base_rotation.as_matrix()[1,0],base_rotation.as_matrix()[0,0])
    rq=np.array([math.cos(heading/2),0.,0.,math.sin(heading/2)])
    robot=UsdGeom.Xform.Define(stage,'/World/Robot')
    for key,value in [('left_hand','ThreeFinger'),('right_hand','ThreeFinger'),('Physics','PhysX'),('Sensor','None'),('Thor','None')]:
        robot.GetPrim().GetVariantSets().AddVariantSet(key).SetVariantSelection(value)
    robot.GetPrim().GetReferences().AddReference(os.path.relpath(ASSET,folder).replace('\\','/'))
    matrix=Gf.Matrix4d().SetRotate(Gf.Quatd(float(rq[0]),Gf.Vec3d(*map(float,rq[1:]))));matrix.SetTranslateOnly(Gf.Vec3d(*map(float,rp)))
    robot.MakeMatrixXform().Set(matrix)
    for _ in range(6):
        for prim in list(Usd.PrimRange(robot.GetPrim())):
            if prim.IsInstanceable():prim.SetInstanceable(False)
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    anchor=UsdPhysics.FixedJoint.Define(stage,'/World/Robot/TaskBaseAnchor');anchor.CreateBody1Rel().SetTargets(['/World/Robot/pelvis'])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*map(float,rp)));anchor.CreateLocalRot0Attr(Gf.Quatf(float(rq[0]),Gf.Vec3f(*map(float,rq[1:]))));UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    from fixed_base_articulation import copy_articulation_configuration
    copy_articulation_configuration(stage.GetPrimAtPath('/World/Robot/pelvis'),anchor.GetPrim())
    joints=dict(zip(arrays['joint_names'].tolist(),arrays['joint_positions_rad'][0]))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            value=float(joints.get(prim.GetName(),0))
            drive=UsdPhysics.DriveAPI.Apply(prim,'angular');drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(250);drive.CreateDampingAttr(15);drive.CreateMaxForceAttr(100)
            drive.CreateTargetPositionAttr(math.degrees(value))
            prim.AddAppliedSchema('PhysicsJointStateAPI:angular');prim.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(math.degrees(value))
    names=arrays['g1_link_names'].tolist();positions=arrays['g1_positions_m'][0]
    wrists=[positions[names.index(s+'_wrist_yaw_link')] for s in ('left','right')]
    center=(wrists[0]+wrists[1])/2;center=np.asarray(center,dtype=float)
    group=record['config']['task_group_id'];is_headphone=group.startswith('headphone')
    initial_joints={n:float(v) for n,v in joints.items()}
    locked=[]
    for name in initial_joints:
        if any(part in name for part in ('hip_','knee_','ankle_')):
            initial_joints[name]=.05 if 'knee_' in name else -.05 if 'ankle_pitch' in name else 0.
            locked.append(name)
    root,graph=joint_graph(stage);author_pose(stage,forward_kinematics(root,graph,initial_joints))
    ground_shift=-min(float(b['points'][:,2].min()) for b in collision_boxes(stage))
    rp[2]+=ground_shift;matrix.SetTranslateOnly(Gf.Vec3d(*map(float,rp)));robot.MakeMatrixXform().Set(matrix)
    anchor.GetLocalPos0Attr().Set(Gf.Vec3f(*map(float,rp)))
    root,graph=joint_graph(stage);forward=root[:2,0];forward=forward/np.linalg.norm(forward)
    lateral=np.array([-forward[1],forward[0]])
    yaw=math.atan2(lateral[1],lateral[0]);table_q=[math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    table_rotation=Rotation.from_euler('z',yaw)
    jar_position=None;grasp_errors=None
    if group=='open_jar':
        jar_position=np.array([*(rp[:2]+forward*.36),float(rp[2]+.065)])
        initial_joints,grasp_errors=jar_grasp_pose(stage,initial_joints,jar_position,jar_position+[0,0,.068],forward)
        surface_fit={}
        for side in ('left','right'):
            initial_joints,surface_fit[side]=calibrate_gripper(stage,initial_joints,side,np.array([.12,-.065 if side=='left' else .065,0.]),
                                                             .046 if side=='left' else .049,.06 if side=='left' else .008,2 if side=='left' else 1)
    poses=forward_kinematics(root,graph,initial_joints);author_pose(stage,poses)
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.IsA(UsdPhysics.RevoluteJoint):
            value=math.degrees(initial_joints.get(prim.GetName(),0.))
            UsdPhysics.DriveAPI.Get(prim,'angular').GetTargetPositionAttr().Set(value)
            if group=='open_jar' and '_hand_' not in prim.GetName():
                drive=UsdPhysics.DriveAPI.Get(prim,'angular');drive.GetStiffnessAttr().Set(2000.);drive.GetDampingAttr().Set(80.)
            if group=='open_jar' and '_hand_' in prim.GetName():
                drive=UsdPhysics.DriveAPI.Get(prim,'angular');drive.GetStiffnessAttr().Set(30.);drive.GetDampingAttr().Set(1.);drive.GetMaxForceAttr().Set(1.)
            prim.GetAttribute('state:angular:physics:position').Set(value)
    robot_boxes=collision_boxes(stage)
    top=.72
    center=np.array([*(rp[:2]+forward*(.26+.325)),top])
    config=copy.deepcopy(record['config']);config['target_rules']={'scene_relation':config['target_rules']['_unassigned']}
    spec={'number':number,'sample':row['key'],'task_group':group,'checker':record['group']['checker_id'],
          'variant_sample':{'dataset':row['dataset'],'sample_id':row['sample_id']+'__interactive_v2'},
          'criteria_commit':criteria['commit'],'source_motion_sha256':hashlib.sha256((bundle/meta['motion']).read_bytes()).hexdigest(),
          'scene_revision':2,'initial_joint_positions_rad':initial_joints,
          'locked_joint_names':locked,'robot_grounding_translation_z_m':ground_shift,
          'robot_base_orientation':'upright_yaw_only','source_root_quaternion_wxyz':source_rq.tolist(),
          'physics_dt':1/120,'objects':{},'supports':{},'regions':{},'goals':{},
          'assumptions':['Authored scene adaptation, not original environment reconstruction.',
                         'G1 fixed-base physical articulation; source upper-body motion with documented adaptations, neutral grounded lower body.',
                         'Source Sharpa fingers mapped to G1 Dex3 curl; NTU has no observed fingers and uses open grippers.',
                         'Friction 0.8 static / 0.6 dynamic; rigid object dimensions and masses are explicit authoring assumptions.'],
          'config':config}
    def support(name,xy,width,depth,z):
        path='/World/Supports/'+name;xy=np.asarray(xy,dtype=float).copy()
        cfg={'path':path,'top':z,'center':[float(xy[0]),float(xy[1]),z],
             'quaternion_wxyz':table_q,'width':width,'depth':depth,'thickness':.05,'back_and_sides':name in ('cabinet','dishwasher')}
        for attempt in range(50):
            cfg['center']=[float(xy[0]),float(xy[1]),z]
            if not support_clearance(robot_boxes,{name:cfg},.025):break
            xy+=forward*.025
        else:raise ValueError('Cannot place collision-free table: '+name)
        body(stage,path,(float(xy[0]),float(xy[1]),z-.025),1,True,q=table_q)
        shape(stage,path+'/Top',(0,0,0),(width,depth,.05),(.42,.25,.12))
        for i,(x,y) in enumerate(( (x,y) for x in (-width/2+.045,width/2-.045) for y in (-depth/2+.045,depth/2-.045))):
            shape(stage,path+f'/Leg{i}',(x,y,-z/2),(.05,.05,z-.05),(.16,.19,.21))
        spec['supports'][name]=cfg
        spec['regions'][name]={'min':[-width/2,-depth/2,z-.015], 'max':[width/2,depth/2,z+.40],
                               'frame_origin':[float(xy[0]),float(xy[1]),0.], 'frame_quaternion_wxyz':table_q}
        return xy
    def surface_point(name,xy):
        return np.asarray(spec['supports'][name]['center'])[:2]+table_rotation.apply([*xy,0.])[:2]
    def prop(name,cls,pos,size,kind='box',mass=.15,parts=None):
        path='/World/Objects/'+name;body(stage,path,pos,mass)
        if parts:
            for i,part in enumerate(parts):
                mesh=shape(stage,path+f'/Part{i}',part['pos'],part['size'],part.get('color',(.15,.2,.25)),part.get('kind','box'))
                if 'yaw' in part:
                    mesh.AddRotateZOp().Set(part['yaw'])
                    ops=mesh.GetOrderedXformOps();mesh.SetXformOpOrder(sorted(ops,key=lambda op:0 if op.GetOpType()==UsdGeom.XformOp.TypeTranslate else 2 if op.GetOpType()==UsdGeom.XformOp.TypeScale else 1))
        else:shape(stage,path+'/Shape',(0,0,0),size,(.85,.4,.13) if cls=='lid' else (.25,.55,.85),kind)
        spec['objects'][name]={'path':path,'class_id':cls,'initial_position':list(map(float,pos)),'size':size,'kind':kind,'mass':mass}
    if is_headphone:
        center[:2]=support('table',center[:2],.8,.65,top)
        torso_pose=poses['/World/Robot/torso_link'];torso_pos=torso_pose[:3,3];tq=Rotation.from_matrix(torso_pose[:3,:3]).as_quat();torso_q=np.r_[tq[3],tq[:3]]
        rotation=Gf.Rotation(Gf.Quatd(float(torso_q[0]),Gf.Vec3d(*map(float,torso_q[1:]))))
        head_pos=np.asarray(torso_pos)+np.asarray(rotation.TransformDir(Gf.Vec3d(0,0,.385)))
        body(stage,'/World/HeadProxy',head_pos,.3,q=torso_q)
        for prim in Usd.PrimRange(robot.GetPrim()):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and '/collisions/head_link/' in str(prim.GetPath()):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        head_shape=shape(stage,'/World/HeadProxy/Shape',(0,0,0),(.16,.14,.19),(.52,.56,.60))
        UsdGeom.Imageable(head_shape.GetPrim()).MakeInvisible()
        joint=UsdPhysics.FixedJoint.Define(stage,'/World/HeadMount');joint.CreateBody0Rel().SetTargets(['/World/Robot/torso_link']);joint.CreateBody1Rel().SetTargets(['/World/HeadProxy'])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,.385));joint.CreateLocalRot0Attr(Gf.Quatf(1))
        ear_offsets=[[0,-.07,0],[0,.07,0]]
        headphone_pos=head_pos+[0,0,.003] if group=='headphone_take_off' else np.array([center[0],center[1],top+.13])
        parts=[{'pos':[0,s*.095,0],'size':[.07,.04,.11]} for s in (-1,1)]
        parts += [{'pos':[0,s*.095,.055],'size':[.025,.025,.10]} for s in (-1,1)]
        parts += [{'pos':[0,0,.105],'size':[.08,.215,.025]}]
        prop('headphone','headphone',headphone_pos,[.07,.26,.21],parts=parts,mass=.24)
        if group=='headphone_take_off':
            stage.GetPrimAtPath('/World/Objects/headphone').GetAttribute('xformOp:orient').Set(Gf.Quatf(float(torso_q[0]),Gf.Vec3f(*map(float,torso_q[1:]))))
        spec['headphone']={'head_path':'/World/HeadProxy','ear_targets_local':ear_offsets,'earcups_local':[[0,-.075,0],[0,.075,0]]}
        spec['assumptions'].append('Rigid compound headphone and robot head proxy, no soft padding deformation; ear targets are authored annotations.')
        spec['assumptions'].append('Head proxy replaces the native head collider at torso-local z=0.385 m, matching the vendor head collision bounds; the torso collider remains active.')
    elif group=='open_jar':
        support('table',center[:2],.8,.65,top)
        pos=jar_position
        walls=[{'pos':[.042*math.cos(i*math.tau/32),.042*math.sin(i*math.tau/32),0.], 'size':[.008,.010,.12],'yaw':i*360/32,'color':[.5,.3,.12]} for i in range(32)]
        walls.append({'pos':[0,0,-.056],'size':[.045,.045,.008],'kind':'cylinder','color':[.5,.3,.12]})
        prop('jar','jar',pos,[.045,.045,.12],kind='cylinder',mass=.35,parts=walls)
        prop('lid','lid',pos+[0,0,.068],[.049,.049,.016],kind='cylinder',mass=.06)
        spec['screw']={'pitch_m':.006,'turns':2,'stiffness_N_m':1500.,'damping_N_s_m':3.,'radial_stiffness_N_m':800.,'torque_limit_Nm':1.5,'force_limit_N':15.,'initial_center_gap_m':.068,'jar_radius_m':.038,'lid_radius_m':.049}
        grasp_paths=[]
        for side,name in [('left','jar'),('right','lid')]:
            palm=f'/World/Robot/{side}_hand/{side}_hand_palm_link';object_path=spec['objects'][name]['path']
            relative=np.linalg.inv(poses[palm]);point=relative[:3,:3]@np.asarray(spec['objects'][name]['initial_position'])+relative[:3,3]
            rq_grasp=Rotation.from_matrix(relative[:3,:3]).as_quat()
            path=f'/World/InitialGrasps/{side}_{name}';joint=UsdPhysics.FixedJoint.Define(stage,path)
            joint.CreateBody0Rel().SetTargets([palm]);joint.CreateBody1Rel().SetTargets([object_path])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,point)));joint.CreateLocalRot0Attr(Gf.Quatf(float(rq_grasp[3]),Gf.Vec3f(*map(float,rq_grasp[:3]))))
            joint.CreateExcludeFromArticulationAttr(True);joint.CreateBreakForceAttr(200.);joint.CreateBreakTorqueAttr(5.)
            grasp_paths.append(path)
        spec['initial_grasp']={'kind':'pregrasp_constraint_proxy','left_object':'jar','right_object':'lid','ik_errors':grasp_errors,
                               'gravity_hold_validation_required':True,'attachment_joints':True,'joint_paths':grasp_paths,
                               'friction_grasp_verified':False,'sampled_convex_surface_fit_m':surface_fit}
        spec['control_adaptation']='IK initial body pose plus source joint-angle increments; explicit initial Dex3 closure held constant'
        spec['assumptions'].append('Jar starts in a pre-established grasp: explicit breakable PhysX fixed constraints support jar in left palm and lid in right palm. This is an initial grasp proxy, not demonstrated friction grasping or autonomous acquisition. Opening index/middle fingers releases a constraint; no automatic reattachment.')
        spec['assumptions'].append('Force-based compliant screw constraint, not triangle-mesh threads. No object pose is assigned during execution; release requires two relative revolutions and axial travel.')
    else:
        source='board' if group=='clear_board' else 'dishwasher' if group=='unload_dishwasher' else 'cabinet'
        target='destination';center[:2]=support(source,center[:2]-lateral*.36,.60,.65,top)
        target_xy=support(target,np.asarray(rp[:2])+forward*(.26+.325)+lateral*.36,.60,.65,top)
        if source in ('cabinet','dishwasher'):
            base=spec['supports'][source]['path']
            for i,x in enumerate((-.30,.30)):shape(stage,base+f'/Side{i}',(x,0,.185),(.025,.65,.32),(.65,.7,.72))
            shape(stage,base+'/Back',(0,-.325,.185),(.60,.025,.32),(.65,.7,.72))
        counts=record['config']['task_rules'].get('class_counts') or ({'supply_box':1} if group!='clear_board' else {'board_item':2})
        items=[cls for cls,count in counts.items() for _ in range(count)]
        for i,cls in enumerate(items):
            kind='cylinder' if cls in ('large_plate','small_plate','bowl','mug','glass') else 'box'
            # Objects are simplified rigid props with non-overlapping grid slots.
            r={'large_plate':.065,'small_plate':.05,'bowl':.045,'mug':.035,'glass':.03}.get(cls,.045)
            size=[r,r,.025 if 'plate' in cls else .075] if kind=='cylinder' else [.07,.05,.06]
            xy=surface_point(source,[(-.21+(i%4)*.14) if len(items)>4 else (i-.5)*.1,(-.23+(i//4)*.12) if len(items)>4 else .17])
            name=f'{cls}_{i:02d}';prop(name,cls,[float(xy[0]),float(xy[1]),top+size[2]/2+.002],size,kind)
            spec['goals'][name]={'class_id':cls,'initial_region':source,'final_region':target,'mode':'placed','support_id':target,'holder_id':'none'}
        config['task_rules']['object_goals']=spec['goals'];config['task_rules']['class_counts']=counts
        if source=='board':
            spec['residue']={'model':'tracked rigid crumb footprints on the cutting board','initial_count':6,'radius_m':.007}
            for i in range(6):
                xy=surface_point(source,[.02*i,.10]);prop(f'crumb_{i}','residue',[*map(float,xy),top+.007],[.007,.007,.01],kind='cylinder',mass=.002)
            spec['assumptions'].append('Board residue is six explicit rigid crumbs; staining, wet residue and deformation are outside this model.')
        spec['assumptions'].append('Objects/destinations are author-defined; original task config leaves these unassigned. Dish props use simplified cylindrical solids, not hollow dish interiors.')
    spec['initial_furniture_clearance']={'method':'conservative collider bounds in each table frame','margin_m':.025,
                                       'includes_back_and_sides':True,'tabletop_and_legs_hits':support_clearance(robot_boxes,spec['supports'],.025)}
    spec['assumptions'].append('Scene revision 2: adapted initial joint pose authored into USD, oriented grounded tables with four legs; conservative 25 mm initial robot/furniture clearance including side/back panels.')
    spec['assumptions'].append('Manipulation variant uses an upright yaw-only fixed base and neutral lower-body stance, grounded from collision geometry; original source root tilt and lower-body animation are retained only in MotionOnly playback.')
    view_xy=rp[:2]+forward*2.0+lateral*1.4
    eye=Gf.Vec3d(float(view_xy[0]),float(view_xy[1]),1.75);target=Gf.Vec3d(float((center[0]+rp[0])/2),float((center[1]+rp[1])/2),.95)
    cam=UsdGeom.Camera.Define(stage,'/World/Camera');cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse());cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100));cam.CreateFocalLengthAttr(32)
    stage.GetRootLayer().Save()
    config['sample']=copy.deepcopy(spec['variant_sample'])
    spec['scene_sha256']=hashlib.sha256((folder/'initial.usda').read_bytes()).hexdigest()
    spec['robot_root_asset_sha256']=hashlib.sha256(ASSET.read_bytes()).hexdigest()
    (folder/'scene.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'bound_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    if group=='unload_dishwasher':
        # The generic inventory branch binds IDs only. A real appliance replaces
        # its temporary support geometry before the build is returned.
        from build_dishwasher_scene import upgrade
        upgrade(folder)
    return {'number':number,'task_group':group,'objects':len(spec['objects']),'scene':str(folder/'initial.usda'),'status':'BUILT_NOT_PHYSICS_VALIDATED'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--numbers',nargs='*',type=int,default=NUMBERS);a=p.parse_args()
    if set(a.numbers)-set(NUMBERS):p.error('Only available object-interaction clips are supported')
    index=json.loads((ROOT/'motion_player/index.json').read_text(encoding='utf-8'));criteria=json.loads((ROOT/'motion_player/success_criteria.json').read_text(encoding='utf-8'))
    OUT.mkdir(parents=True,exist_ok=True)
    results=[build(n,index,criteria) for n in a.numbers]
    inventory=[]
    for n in NUMBERS:
        path=OUT/f'{n:03d}'/'scene.json'
        if path.exists():
            spec=json.loads(path.read_text(encoding='utf-8'))
            inventory.append({'number':n,'task_group':spec['task_group'],'objects':len(spec['objects']),
                              'scene':str(path.with_name('initial.usda')),'status':'BUILT_NOT_PHYSICS_VALIDATED'})
    (OUT/'build_report.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
