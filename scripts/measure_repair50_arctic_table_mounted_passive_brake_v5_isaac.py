"""Physical object/contact measurement under immutable native hand references.

The explicit MANO-to-Sharpa mapping is audited before this experiment. Hands
follow those references; object parts are dynamic, connected by the source
hinge, and receive no runtime pose/velocity/force commands. This is contact
replay, not policy success. No task PASS is inferred from replay/finite arrays.
"""
from pathlib import Path
import argparse,json,hashlib,os,traceback
import numpy as np
from scipy.spatial.transform import Rotation
from measured_contact_slip import aggregate_normal_force_matrix,patch_slip

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--held-negative',action='store_true')
p.add_argument('--initial-twist',choices=['zero','source'],default='zero');p.add_argument('--render',action='store_true')
p.add_argument('--support-table',type=Path,help='Hash-bound stationary support with all-frame source-hand clearance evidence')
p.add_argument('--secondary-support-table',type=Path,help='Additional audited physical workbench; source object remains free, no fixture')
p.add_argument('--physical-source-fingers',action='store_true',help='Track original morphology joint references with URDF-limited physical drives')
p.add_argument('--articulated-source-fingers',action='store_true',help='Use proper reduced-coordinate hands, attached to source-controlled wrist proxies')
p.add_argument('--source-finger-velocity-feedforward',action='store_true',help='Use the exact substep derivative of the unchanged native joint references as drive velocity target')
p.add_argument('--laptop-grip-rail-mm',type=float,default=0.,help='Separate authored removable grip accessory; source laptop meshes remain intact')
p.add_argument('--author-object-dynamics',action='store_true',help='Use pinned ArtiGrasp object inertials/passive joint dynamics instead of earlier authored mass guesses')
p.add_argument('--scene-calibration',type=Path,help='Audited constant object-only initial translation from early source contact correspondence')
p.add_argument('--continuous-contact-measurement',action='store_true',help='Disable object sleep for continuous resting support-force measurement; no added forces or changed references')
p.add_argument('--passive-hinge-friction',type=float,help='Explicit object-only passive joint-friction coefficient experiment; author URDF stays unchanged')
p.add_argument('--object-surface-friction',type=float,help='Separate authored object contact-surface coating; shared geometry/source refs unchanged')
p.add_argument('--passive-appliance-dock',action='store_true',help='Explicit bench-mounted appliance variant, not a hand-object attachment; requires independent semantic review')
p.add_argument('--finger-drive-stiffness',type=float,default=5.,help='Authored SI Nm/rad physical controller gain; unchanged source finger references and URDF torque limits')
p.add_argument('--finger-drive-damping',type=float,default=.05,help='Authored SI Nm*s/rad physical controller damping')
p.add_argument('--passive-gravity-brake',action='store_true',help='Separate authored passive hinge variant, not captured-object calibration')
a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
assert not a.passive_gravity_brake or (a.author_object_dynamics and a.passive_hinge_friction is None and not a.laptop_grip_rail_mm)
(a.output/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes())
observer_bytes=Path(__file__).with_name('measured_contact_slip.py').read_bytes()
(a.output/'contact_observer_snapshot.py').write_bytes(observer_bytes)
assert not a.articulated_source_fingers or a.physical_source_fingers
assert not a.source_finger_velocity_feedforward or a.physical_source_fingers
assert 0<=a.laptop_grip_rail_mm<=20
assert a.passive_hinge_friction is None or 0<=a.passive_hinge_friction<=1
assert a.passive_hinge_friction is None or a.author_object_dynamics
assert a.object_surface_friction is None or .1<=a.object_surface_friction<=1.
r=Path(__file__).resolve().parents[1];bundle=next((a.input/'motion_player/bundles').iterdir())
metadata=json.loads((bundle/'sample.json').read_text());package=json.loads((a.input/'package_report.json').read_text())
for item in json.loads((bundle/'checksums.json').read_text())['files']:
    f=bundle/item['path'];assert f.stat().st_size==item['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256']
with np.load(bundle/'motion.npz',allow_pickle=False) as z:source={k:z[k].copy() for k in z.files}
times=source['target_times_seconds'];assert np.all(np.diff(times)>0)
paths=[path for side in ('left','right') for path in metadata['actor_prim_paths'][side].values()]
positions=np.concatenate([source[s+'_positions_m'] for s in ('left','right')],axis=1)
quaternions=np.concatenate([source[s+'_quaternions_wxyz'] for s in ('left','right')],axis=1)
initial_hand_reference={path:(positions[0,i].copy(),quaternions[0,i].copy()) for i,path in enumerate(paths)}
object_names=source['object_link_names'].tolist();assert set(object_names)=={'bottom','top'}
object_paths=[metadata['actor_prim_paths']['object'][n] for n in object_names]
scene_offset=np.zeros(3);calibration=None
if a.scene_calibration:
    calibration=json.loads(a.scene_calibration.read_text());assert calibration['status']=='SOURCE_CONTACT_CALIBRATION_CANDIDATE' and calibration['id']==package['id']
    assert calibration['input_motion_sha256']==hashlib.sha256((bundle/'motion.npz').read_bytes()).hexdigest()
    assert not calibration['task_rewards_or_final_goals_used'];scene_offset=np.array(calibration['scene_offset_m'])
    assert np.linalg.norm(scene_offset)<=calibration['maximum_translation_norm_m']
report={'id':package['id'],'sample_id':metadata['sample_id'],'user_id':metadata['user_id'],
        'evidence_link':f"https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{package['id']}",
        'status':'RUNNING','scope':'PHYSICAL_OBJECT_STATE_UNDER_AUDITED_SOURCE_HAND_MORPHOLOGY',
        'control':'HELD_INITIAL_HANDS' if a.held_negative else 'ORIGINAL_FRAME_MORPHOLOGY_REFERENCE',
        'object_runtime_pose_commands':0,'object_runtime_velocity_commands':0,'external_object_forces':0,'hand_object_constraints':0,
        'task_success':'NOT_VALIDATED','source_persona_success':'NOT_VALIDATED','policy_tested':False,
        'original_source_motion_or_timestamps_modified':False,'mapping_audit_sha256':metadata['mapping_audit_sha256'],
        'input_motion_sha256':hashlib.sha256((bundle/'motion.npz').read_bytes()).hexdigest(),
        'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
def save():
    f=a.output/'report.pending.json';f.write_text(json.dumps(report,indent=2));f.replace(a.output/'report.json')
save()
if calibration:
    report['scene_only_initial_object_calibration']={'translation_m':scene_offset.tolist(),'calibration_sha256':hashlib.sha256(a.scene_calibration.read_bytes()).hexdigest(),'source_object_reference_edited':False,'runtime_object_commands':0}
import osqp
from isaacsim import SimulationApp
gpu=int(os.environ.get('ISAAC_GPU_INDEX','5'))
app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=6,
                       create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false']))
try:
    import omni.usd,omni.physx,omni.timeline,omni.physics.tensors,carb
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,PhysxSchema
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from source_pose_sampling import between_positions,between_quaternions
    ctx=omni.usd.get_context();ctx.open_stage(str(bundle/'scene.usdc'))
    for _ in range(4):app.update()
    stage=ctx.get_stage();stage.SetEditTarget(stage.GetSessionLayer());stage.SetEndTimeCode(0)
    def set_initial(path,position,q):
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder()
        m=np.eye(4);m[:3,3]=position;m[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        xf.AddTransformOp(opSuffix='physical_initial').Set(Gf.Matrix4d(m.T.tolist()));xf.SetResetXformStack(True)
    for i,path in enumerate(paths):
        set_initial(path,positions[0,i],quaternions[0,i]);prim=stage.GetPrimAtPath(path)
        api=UsdPhysics.RigidBodyAPI.Apply(prim);api.CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
    finger_drives={};finger_paths=[];joint_frames={};finger_references={};wrist_proxies={}
    if a.physical_source_fingers:
        from arctic_source_finger_drives import configure
        finger_drives,finger_references,finger_paths,joint_frames,actuation=configure(stage,metadata,package,r,a.articulated_source_fingers,a.finger_drive_stiffness,a.finger_drive_damping)
        report['source_finger_actuation']=actuation
        helper=Path(__file__).with_name('arctic_source_finger_drives.py')
        helper_bytes=helper.read_bytes();assert hashlib.sha256(helper_bytes).hexdigest()==actuation['helper_sha256']
        (a.output/'finger_drive_helper_snapshot.py').write_bytes(helper_bytes)
        report['source_finger_actuation']['native_reference_velocity_feedforward']=a.source_finger_velocity_feedforward
        wrist_proxies=actuation['controlled_wrist_proxy_to_source_palm']
    controlled_paths=list(wrist_proxies) if wrist_proxies else [path for path in paths if path not in finger_paths]
    object_class=metadata['sample_id'].split('/')[1].split('_')[0]
    mass={'box':(.3,.1),'laptop':(1.,.45),'capsulemachine':(2.,.2),'ketchup':(.4,.015)}[object_class]
    author_links={};author_joint=None
    if a.author_object_dynamics:
        import xml.etree.ElementTree as ET
        author_file=r/f'data/private/arctic47_authorized_20261019/object_articulations/{object_class}.urdf'
        author_tree=ET.parse(author_file).getroot();author_links={v.get('name'):v for v in author_tree.findall('link')}
        author_joint=author_tree.find('joint');assert author_joint.find('axis').get('xyz')=='0 0 -1'
        mass=tuple(float(author_links[name].find('inertial/mass').get('value')) for name in ('bottom','top'))
        report['author_object_dynamics']={'urdf_sha256':hashlib.sha256(author_file.read_bytes()).hexdigest(),
            'upstream_revision':'92fb30785da8938dc37328987f430eeaff0e9097','mass_kg':dict(zip(('bottom','top'),mass)),
            'provenance':'Pinned author simulated inertials, not physical measurements of the captured object',
            'source_motion_or_object_reference_arrays_modified':False}
    for i,path in enumerate(object_paths):
        set_initial(path,source['object_positions_m'][0,i]+scene_offset,source['object_quaternions_wxyz'][0,i])
        prim=stage.GetPrimAtPath(path);api=UsdPhysics.RigidBodyAPI.Apply(prim);api.CreateKinematicEnabledAttr(False)
        if a.continuous_contact_measurement:
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass[object_names[i]=='top'])
        if a.author_object_dynamics:
            from arctic_source_finger_drives import frame
            inertial=author_links[object_names[i]].find('inertial');origin=frame(inertial.find('origin'));v=inertial.find('inertia')
            inertia=np.array([[float(v.get('ixx')),float(v.get('ixy')),float(v.get('ixz'))],
                              [float(v.get('ixy')),float(v.get('iyy')),float(v.get('iyz'))],
                              [float(v.get('ixz')),float(v.get('iyz')),float(v.get('izz'))]])
            eigen,basis=np.linalg.eigh(origin[:3,:3]@inertia@origin[:3,:3].T);assert eigen.min()>0
            if np.linalg.det(basis)<0:basis[:,0]*=-1
            api_mass=UsdPhysics.MassAPI(prim);api_mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float,origin[:3,3])))
            api_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,eigen)));quat=Rotation.from_matrix(basis).as_quat()
            api_mass.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))))
        if a.initial_twist=='source':
            dt=float(times[1]-times[0]);velocity=(source['object_positions_m'][1,i]-source['object_positions_m'][0,i])/dt
            rot=Rotation.from_quat(source['object_quaternions_wxyz'][:2,i][:,[1,2,3,0]])
            omega=(rot[1]*rot[0].inv()).as_rotvec()/dt
            api.CreateVelocityAttr(Gf.Vec3f(*map(float,velocity)));api.CreateAngularVelocityAttr(Gf.Vec3f(*map(float,np.rad2deg(omega))))
    joint=UsdPhysics.RevoluteJoint.Define(stage,'/World/object/PhysicalHinge')
    joint.CreateBody0Rel().SetTargets([object_paths[object_names.index('bottom')]])
    joint.CreateBody1Rel().SetTargets([object_paths[object_names.index('top')]])
    joint.CreateAxisAttr('Z');joint.CreateLocalPos0Attr(Gf.Vec3f(0));joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    # One shared class-wide calibrated envelope; no per-target clipping.
    library=json.loads((r/'outputs/repair50_20261019/arctic47_objects/library_report.json').read_text())
    model=library['models'][object_class]
    if a.author_object_dynamics:assert report['author_object_dynamics']['urdf_sha256']==model['author_urdf_sha256']
    joint.CreateLowerLimitAttr(float(np.rad2deg(model['joint_limits_rad'][0])))
    joint.CreateUpperLimitAttr(float(np.rad2deg(model['joint_limits_rad'][1])));joint.CreateCollisionEnabledAttr(False)
    report['shared_object_asset_sha256']=model['sha256']
    report['joint_limits_rad']=model['joint_limits_rad']
    if a.author_object_dynamics:
        bottom=stage.GetPrimAtPath(object_paths[object_names.index('bottom')]);UsdPhysics.ArticulationRootAPI.Apply(bottom)
        articulation=PhysxSchema.PhysxArticulationAPI.Apply(bottom);articulation.CreateEnabledSelfCollisionsAttr(False)
        if a.continuous_contact_measurement:articulation.CreateSleepThresholdAttr(0.)
        articulation.CreateSolverPositionIterationCountAttr(16);articulation.CreateSolverVelocityIterationCountAttr(4)
        rb=Rotation.from_quat(source['object_quaternions_wxyz'][0,object_names.index('bottom')][[1,2,3,0]])
        rt=Rotation.from_quat(source['object_quaternions_wxyz'][0,object_names.index('top')][[1,2,3,0]])
        initial_joint_angle=float((rb.inv()*rt).as_rotvec()[2])
        state=PhysxSchema.JointStateAPI.Apply(joint.GetPrim(),UsdPhysics.Tokens.angular)
        state.CreatePositionAttr(float(np.rad2deg(initial_joint_angle)));state.CreateVelocityAttr(0.)
        if a.initial_twist=='source':
            rb1=Rotation.from_quat(source['object_quaternions_wxyz'][1,object_names.index('bottom')][[1,2,3,0]])
            rt1=Rotation.from_quat(source['object_quaternions_wxyz'][1,object_names.index('top')][[1,2,3,0]])
            next_angle=float((rb1.inv()*rt1).as_rotvec()[2])
            state.GetVelocityAttr().Set(float(np.rad2deg((next_angle-initial_joint_angle)/(times[1]-times[0]))))
        dynamics=author_joint.find('dynamics');damping=float(dynamics.get('damping','0'));friction=float(dynamics.get('friction','0'))
        api_joint=PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim());api_joint.CreateJointFrictionAttr(friction)
        api_joint.CreateMaxJointVelocityAttr(float(np.rad2deg(float(author_joint.find('limit').get('velocity')))))
        if damping:
            passive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');passive.CreateTypeAttr('force')
            passive.CreateStiffnessAttr(0.);passive.CreateDampingAttr(float(np.deg2rad(damping)))
            passive.CreateTargetVelocityAttr(0.);passive.CreateMaxForceAttr(float(author_joint.find('limit').get('effort')))
        report['author_object_dynamics'].update(reduced_coordinate_object=True,joint_damping_Nm_s_per_rad=damping,
            joint_friction_coefficient=friction,active_object_motor=False,passive_damping_only=True)
        if a.passive_gravity_brake:
            from repair50_passive_hinge_brake import configure as configure_passive_brake
            brake=configure_passive_brake(joint,author_links['top'],float(author_joint.find('limit').get('effort')))
            helper=Path(__file__).with_name('repair50_passive_hinge_brake.py')
            (a.output/'passive_hinge_helper_snapshot.py').write_bytes(helper.read_bytes())
            report['authored_passive_hinge_brake']=brake
        if a.passive_hinge_friction is not None:
            api_joint.GetJointFrictionAttr().Set(a.passive_hinge_friction)
            report['authored_passive_hinge_variant']=dict(
                author_joint_friction_coefficient=friction,
                applied_joint_friction_coefficient=a.passive_hinge_friction,
                source_urdf_modified=False,active_object_motor=False,
                provenance='Uncalibrated passive mechanical-friction experiment, not captured-object measurement',
                task_thresholds_changed=False,source_arrays_or_timestamps_modified=False)
    if a.laptop_grip_rail_mm:
        assert object_class=='laptop','This accessory is only a laptop scene variant'
        radius=a.laptop_grip_rail_mm/1000
        top_path=object_paths[object_names.index('top')];bottom_path=object_paths[object_names.index('bottom')]
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath(top_path+'/Geometry'));vertices=np.asarray(mesh.GetPointsAttr().Get(),float)
        bottom_vertices=np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(bottom_path+'/Geometry')).GetPointsAttr().Get(),float)
        _,basis=np.linalg.eigh(np.cov(vertices.T));normal,height_axis,width_axis=basis[:,0],basis[:,1],basis[:,2]
        if np.dot(normal,vertices.mean(0)-bottom_vertices.mean(0))<0:normal=-normal
        if np.dot(height_axis,vertices.mean(0))<0:height_axis=-height_axis
        center=height_axis*np.max(vertices@height_axis)+normal*(np.max(vertices@normal)+radius)+width_axis*(np.max(vertices@width_axis)+np.min(vertices@width_axis))/2
        length=float(np.ptp(vertices@width_axis)*.86);rail=UsdGeom.Capsule.Define(stage,top_path+'/AuthoredGripRail')
        rail.CreateRadiusAttr(radius);rail.CreateHeightAttr(length);rail.CreateAxisAttr('Z');rail.CreateDisplayColorAttr([Gf.Vec3f(.13,.2,.3)])
        matrix=np.eye(4);matrix[:3,:3]=Rotation.align_vectors(width_axis[None],np.array([[0.,0,1.]]))[0].as_matrix();matrix[:3,3]=center
        rail.MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()));UsdPhysics.CollisionAPI.Apply(rail.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MassAPI(stage.GetPrimAtPath(top_path)).GetMassAttr().Set(mass[1]+.035)
        report['authored_object_accessory']={'object':'laptop','type':'REMOVABLE_PASSIVE_GRIP_RAIL_EXPERIMENT',
            'radius_m':radius,'cylinder_length_m':length,'center_object_local_m':center.tolist(),'added_mass_kg':.035,
            'source_meshes_changed':False,'source_motion_changed':False,'object_actuation':False,'hand_object_constraints':0,
            'source_accessory_observed':False,'method':'One common source-mesh PCA geometry rule; no per-frame fitting or object commands',
            'physical_success':'NOT_VALIDATED'}
    floor=UsdGeom.Cube.Define(stage,'/World/PhysicalFloor');floor.CreateSizeAttr(1.)
    center=np.median(source['object_positions_m'][:,0],axis=0)
    floor.AddTranslateOp().Set(Gf.Vec3d(float(center[0]),float(center[1]),-.025));floor.AddScaleOp().Set(Gf.Vec3f(4,4,.05))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim()).CreateCollisionEnabledAttr(True)
    support_paths=[]
    if a.support_table:
        support=json.loads(a.support_table.read_text())
        assert support['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' and support['source_geometry_sha256']==report['input_motion_sha256']
        assert np.array_equal(np.array(support.get('object_scene_offset_m',[0,0,0])),scene_offset),'Support clearance was not audited for this scene translation'
        spec=support['candidate'];assert spec['conservative_hand_overlap_frames']==0
        xy=np.array(spec['center_xy_m']);height=spec['top_height_m'];thickness=spec['thickness_m'];leg=spec['pedestal_width_m']
        pieces=[('Top',[*xy,height-thickness/2],[spec['width_m'],spec['depth_m'],thickness]),
                ('Pedestal',[*xy,(height-thickness)/2],[leg,leg,height-thickness]),
                ('Foot',[*xy,.012],[.26,.24,.024])]
        mounting_z=0.
        if a.secondary_support_table:
            mounting=json.loads(a.secondary_support_table.read_text())
            assert mounting['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' and mounting['additional_workbench_audit']
            mounting_z=float(mounting['candidate']['top_height_m'])
            assert 0<mounting_z<height-thickness
            # A tabletop riser ends at the workbench surface. Its former floor
            # foot and below-table stem are removed, not hidden/disabled.
            pieces=[pieces[0],('Pedestal',
                [*xy,(mounting_z+height-thickness)/2],
                [leg,leg,height-thickness-mounting_z])]
        for name,center,size in pieces:
            path='/World/SupportTable/'+name;g=UsdGeom.Cube.Define(stage,path);g.CreateSizeAttr(1.)
            g.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));g.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
            g.CreateDisplayColorAttr([Gf.Vec3f(.32,.35,.4)]);UsdPhysics.CollisionAPI.Apply(g.GetPrim()).CreateCollisionEnabledAttr(True);support_paths.append(path)
        report['stationary_support']={'config_sha256':hashlib.sha256(a.support_table.read_bytes()).hexdigest(),'spec':spec,
                                     'task_success':'NOT_VALIDATED','source_hand_clearance':support['hand_clearance_method']}
        report['authored_table_mounted_riser']={
            'enabled':bool(mounting_z),'base_height_m':mounting_z,
            'former_floor_foot_removed':bool(mounting_z),
            'below_workbench_stem_removed':bool(mounting_z),
            'unchanged_above_bench_top_and_stem_geometry':True,
            'physical_success':'NOT_VALIDATED','source_motion_or_clock_modified':False}

    dock_reference=None
    if a.secondary_support_table:
        assert a.support_table,'Secondary bench supplements the initial support'
        bench=json.loads(a.secondary_support_table.read_text())
        assert bench['status']=='CLEAR_ALL_FRAME_SUPPORT_CANDIDATE' and bench['source_geometry_sha256']==report['input_motion_sha256']
        assert bench.get('additional_workbench_audit') and not a.passive_appliance_dock
        assert np.array_equal(np.array(bench['object_scene_offset_m']),scene_offset)
        bs=bench['candidate'];assert bs['conservative_hand_overlap_frames']==0
        bx,by=bs['center_xy_m'];bh=bs['top_height_m'];bt=bs['thickness_m'];bl=bs['pedestal_width_m']
        assert bh<spec['top_height_m']
        for name,center,size in [('Top',[bx,by,bh-bt/2],[bs['width_m'],bs['depth_m'],bt]),
                                  ('Pedestal',[bx,by,(bh-bt)/2],[bl,bl,bh-bt]),
                                  ('Foot',[bx,by,.012],[.26,.24,.024])]:
            path='/World/SecondarySupportTable/'+name;g=UsdGeom.Cube.Define(stage,path);g.CreateSizeAttr(1.)
            g.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));g.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
            g.CreateDisplayColorAttr([Gf.Vec3f(.40,.34,.28)]);UsdPhysics.CollisionAPI.Apply(g.GetPrim()).CreateCollisionEnabledAttr(True);support_paths.append(path)
        rail=bs.get('perimeter_rail_height_m',0.)
        if rail:
            assert 'four_perimeter_rails' in bench['support_parts_checked'] and 0<rail<=.08
            thick=bs['perimeter_rail_thickness_m'];assert thick==.01
            for sign in [-1,1]:
                for axis in ['X','Y']:
                    center=[bx+sign*(bs['width_m']-thick)/2,by,bh+rail/2] if axis=='X' else [bx,by+sign*(bs['depth_m']-thick)/2,bh+rail/2]
                    size=[thick,bs['depth_m'],rail] if axis=='X' else [bs['width_m'],thick,rail]
                    path=f'/World/SecondarySupportTable/Rail{axis}{"Pos" if sign>0 else "Neg"}'
                    g=UsdGeom.Cube.Define(stage,path);g.CreateSizeAttr(1.);g.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)));g.AddScaleOp().Set(Gf.Vec3f(*map(float,size)))
                    g.CreateDisplayColorAttr([Gf.Vec3f(.24,.25,.27)]);UsdPhysics.CollisionAPI.Apply(g.GetPrim()).CreateCollisionEnabledAttr(True);support_paths.append(path)
        report['secondary_stationary_support']=dict(config_sha256=hashlib.sha256(a.secondary_support_table.read_bytes()).hexdigest(),spec=bs,
            source_hand_clearance=bench['hand_clearance_method'],object_constraints=0,
            provenance='Additional authored lower workbench; immutable source arrays, primary support and freely movable object retained')
    if a.passive_appliance_dock:
        assert a.support_table and a.author_object_dynamics and object_class=='capsulemachine'
        assert metadata['sample_id'].split('/')[1].startswith('capsulemachine_use_')
        bottom_path=object_paths[object_names.index('bottom')]
        dock_reference=(source['object_positions_m'][0,object_names.index('bottom')]+scene_offset,
                        source['object_quaternions_wxyz'][0,object_names.index('bottom')])
        fixed=UsdPhysics.FixedJoint.Define(stage,'/World/object/PassiveApplianceDock')
        fixed.CreateBody1Rel().SetTargets([bottom_path]);fixed.CreateBody0Rel().SetTargets([])
        fixed.CreateLocalPos0Attr(Gf.Vec3f(*map(float,dock_reference[0])))
        q=dock_reference[1];fixed.CreateLocalRot0Attr(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
        fixed.CreateLocalPos1Attr(Gf.Vec3f(0));fixed.CreateLocalRot1Attr(Gf.Quatf(1.));fixed.CreateCollisionEnabledAttr(False)
        # Put a fixed-base articulation root on its world root joint, instead
        # of leaving a floating articulation coupled by an external constraint.
        bottom_prim=stage.GetPrimAtPath(bottom_path)
        bottom_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        bottom_prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        UsdPhysics.ArticulationRootAPI.Apply(fixed.GetPrim())
        dock_articulation=PhysxSchema.PhysxArticulationAPI.Apply(fixed.GetPrim())
        dock_articulation.CreateEnabledSelfCollisionsAttr(False)
        dock_articulation.CreateSolverPositionIterationCountAttr(16);dock_articulation.CreateSolverVelocityIterationCountAttr(4)
        if a.continuous_contact_measurement:dock_articulation.CreateSleepThresholdAttr(0.)
        # Flush fastener heads are contained within the already-audited table
        # top volume, adding no new source-hand collision volume.
        bolt_dx=min(.03,float(spec['width_m'])/2-.004)
        bolt_dy=min(.03,float(spec['depth_m'])/2-.004)
        assert min(bolt_dx,bolt_dy)>0 and thickness>=.004
        for i,(dx,dy) in enumerate([(-bolt_dx,-bolt_dy),(-bolt_dx,bolt_dy),(bolt_dx,-bolt_dy),(bolt_dx,bolt_dy)]):
            bolt=UsdGeom.Cylinder.Define(stage,f'/World/SupportTable/DockFastener{i}')
            bolt.CreateRadiusAttr(.003);bolt.CreateHeightAttr(.004);bolt.CreateAxisAttr('Z')
            bolt.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]+dx),float(xy[1]+dy),height-.002))
            bolt.CreateDisplayColorAttr([Gf.Vec3f(.12,.12,.13)]);UsdPhysics.CollisionAPI.Apply(bolt.GetPrim()).CreateCollisionEnabledAttr(True)
        report['passive_appliance_dock']=dict(joint_path=str(fixed.GetPath()),base_body_path=bottom_path,
            source_capture_fixture_observed=False,object_environment_constraints=1,hand_object_constraints=0,
            fixture_pose_position_m=dock_reference[0].tolist(),fixture_pose_quaternion_wxyz=dock_reference[1].tolist(),
            measured_intact_translation_tolerance_m=.001,measured_intact_rotation_tolerance_rad=.01,
            articulation_root_location='FIXED_WORLD_ROOT_JOINT',
            provenance='Separate authored bench-mounted capsule-machine variant; source portable appliance baseline retained; no robot/body/clock edits',
            requires_semantic_review=True)
    material=UsdShade.Material.Define(stage,'/World/PhysicalContactMaterial');mat=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(.7);mat.CreateDynamicFrictionAttr(.5);mat.CreateRestitutionAttr(.01)
    colliders=[]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics');colliders.append(str(prim.GetPath()))
    assert all(UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get() for path in colliders)
    if a.object_surface_friction is not None:
        coating=UsdShade.Material.Define(stage,'/World/AuthoredObjectContactCoating')
        physical=UsdPhysics.MaterialAPI.Apply(coating.GetPrim());physical.CreateStaticFrictionAttr(a.object_surface_friction)
        physical.CreateDynamicFrictionAttr(a.object_surface_friction*.9);physical.CreateRestitutionAttr(.01)
        PhysxSchema.PhysxMaterialAPI.Apply(coating.GetPrim()).CreateFrictionCombineModeAttr('max')
        coated=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/object')):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(coating,materialPurpose='physics')
                assert UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose='physics')[0].GetPath()==coating.GetPath()
                coated.append(str(prim.GetPath()))
        report['authored_object_contact_coating']=dict(static_friction=a.object_surface_friction,
            dynamic_friction=a.object_surface_friction*.9,restitution=.01,friction_combine_mode='max',collider_paths=coated,
            source_meshes_or_references_changed=False,object_commands=0,
            provenance='Uncalibrated object contact-surface coating experiment, not measured captured-object friction')
    report.update(collision_enabled_count=len(colliders),collision_disabled_count=0,
                  contact_measurement_sleep_policy='OBJECT_SLEEP_DISABLED_CONTINUOUS_SUPPORT_MEASUREMENT' if a.continuous_contact_measurement else 'ENGINE_DEFAULT_SLEEP_RESTING_FORCE_MAY_BE_UNOBSERVED',
                  connected_object_parts_self_collision=False,
                  physical_parameters={'mass_kg':{name:float(UsdPhysics.MassAPI(stage.GetPrimAtPath(path)).GetMassAttr().Get()) for name,path in zip(object_names,object_paths)},'static_friction':.7,'dynamic_friction':.5,'restitution':.01,
                                       'provenance':'Explicit authored assumptions, not source mass/friction measurements'},initial_twist=a.initial_twist)
    stage.Flatten().Export(str(a.output/'private_physical_initial.usdc'))
    report['initial_physical_scene_sha256']=hashlib.sha256((a.output/'private_physical_initial.usdc').read_bytes()).hexdigest()
    # Geometry-derived support clearance uses measured body poses, not source
    # object trajectories. Convex-hull vertices preserve exact mesh extrema.
    from scipy.spatial import ConvexHull
    collision_vertices={};geometry_cache=UsdGeom.XformCache()
    for i,(name,path) in enumerate(zip(object_names,object_paths)):
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath(path+'/Geometry'));vertices=np.asarray(mesh.GetPointsAttr().Get(),float)
        local=[vertices[ConvexHull(vertices).vertices]]
        for child in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if not(child.IsA(UsdGeom.Boundable) and child.HasAPI(UsdPhysics.CollisionAPI)) or child.GetPath()==mesh.GetPath():continue
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','guide','render']).ComputeRelativeBound(child,stage.GetPrimAtPath(path)).ComputeAlignedBox()
            lo,hi=np.array(bounds.GetMin()),np.array(bounds.GetMax());local.append(np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]))
        collision_vertices[name]=np.concatenate(local)
    report['support_reference']={'kind':'AUTHORED_TABLE' if a.support_table else 'UNSPECIFIED',
        'top_height_m':float(spec['top_height_m']) if a.support_table else None,
        'clearance_method':'Measured whole-object pose with exact source-mesh convex support vertices; conservative primitive envelopes for accessories'}
    if a.secondary_support_table:
        report['support_reference'].update(secondary_table_top_height_m=bh,
            clearance_metric_scope='Primary tabletop height only; physical support forces include both audited tables')
    World.clear_instance();world=World(physics_dt=1/240,rendering_dt=1/60,physics_prim_path='/World/Physics',device='cpu')
    hands=world.scene.add(RigidPrim(controlled_paths,name='source_hands',reset_xform_properties=False))
    fingers=world.scene.add(RigidPrim(finger_paths,name='physical_source_fingers',reset_xform_properties=False)) if finger_paths else None
    physical_palms=world.scene.add(RigidPrim(list(wrist_proxies.values()),name='physical_source_palms',reset_xform_properties=False)) if wrist_proxies else None
    all_hand_observer=world.scene.add(RigidPrim(paths,name='measured_hand_links',reset_xform_properties=False))
    filters=paths+['/World/PhysicalFloor']+support_paths;objects={name:world.scene.add(RigidPrim(path,name='source_object_'+name,
        reset_xform_properties=False,track_contact_forces=True,contact_filter_prim_paths_expr=[filters],max_contact_count=32768)) for name,path in zip(object_names,object_paths)}
    SimulationManager.enable_warm_start_callback(False);SimulationManager.enable_post_warm_start_callback(False)
    carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
    timeline=omni.timeline.get_timeline_interface();timeline.set_auto_update(False);timeline.play();app.update();timeline.pause();app.update()
    interface=omni.physx.get_physx_interface();interface.force_load_physics_from_usd();interface.start_simulation()
    view=omni.physics.tensors.create_simulation_view('numpy',stage_id=ctx.get_stage_id());view.set_subspace_roots('/')
    SimulationManager._physics_sim_view=view;SimulationManager._simulation_view_created=True;SimulationManager._warmup_needed=False
    hands.initialize(view)
    if fingers:fingers.initialize(view)
    if physical_palms:physical_palms.initialize(view)
    all_hand_observer.initialize(view)
    for body in objects.values():body.initialize(view);body._contact_view.initialize(view)
    order=[paths.index(wrist_proxies.get(path,path)) for path in hands.prim_paths];positions=positions[:,order];quaternions=quaternions[:,order]
    hands.set_world_poses(positions[0],quaternions[0]);indices=np.arange(len(hands.prim_paths),dtype=np.uint32)
    # Contact filters keep their declared order, independent of tensor-view order.
    left_count=len(metadata['actor_prim_paths']['left'])
    if a.render:
        import omni.replicator.core as rep
        from PIL import Image
        product=rep.create.render_product('/World/Camera',(640,480));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach([product])
        rep.orchestrator.step(delta_time=0,pause_timeline=True);Image.fromarray(rgb.get_data()[...,:3]).save(a.output/'initial.png')
    trace={k:[] for k in ('time','position','quaternion_wxyz','linear_velocity','angular_velocity','hand_force','floor_force','support_force','hinge_angle_rad',
        'hand_palm_position','hand_palm_quaternion_wxyz','contact_slip_speed_m_s','contact_slip_observed','support_clearance_m','support_clearance_observed')}
    sim=omni.physx.get_physx_simulation_interface();maximum_error=0.;maximum_q_error=0.;maximum_palm_error=0.;maximum_palm_q_error=0.
    executed_finger_references=[];executed_finger_values=[]
    velocity_drives={name:attr.GetPrim().GetAttribute('drive:angular:physics:targetVelocity') for name,attr in finger_drives.items()}
    initial_measured={}
    maximum_initial_hand_error=0.;maximum_initial_hand_q_error=0.
    for actor in [hands]+([fingers] if fingers else [])+([physical_palms] if physical_palms else []):
        pp0,qq0=actor.get_world_poses()
        for i,path in enumerate(actor.prim_paths):
            original=wrist_proxies.get(path,path);expected_p,expected_q=initial_hand_reference[original]
            maximum_initial_hand_error=max(maximum_initial_hand_error,float(abs(pp0[i]-expected_p).max()))
            maximum_initial_hand_q_error=max(maximum_initial_hand_q_error,float(min(np.linalg.norm(qq0[i]-expected_q),np.linalg.norm(qq0[i]+expected_q))))
    report['initial_source_hand_pose_readback']={'maximum_position_error_m':maximum_initial_hand_error,'maximum_quaternion_chord_error':maximum_initial_hand_q_error}
    assert maximum_initial_hand_error<1e-5 and maximum_initial_hand_q_error<1e-5,'Physical hand initialization differs from source frame zero'
    maximum_initial_object_error=0.;maximum_initial_object_q_error=0.
    for name,body in objects.items():
        pos,q=body.get_world_poses();initial_measured[name]={'position_m':pos[0].tolist(),'quaternion_wxyz':q[0].tolist(),'velocity':body.get_velocities()[0].tolist()}
        i=object_names.index(name);expected_p=source['object_positions_m'][0,i]+scene_offset;expected_q=source['object_quaternions_wxyz'][0,i]
        maximum_initial_object_error=max(maximum_initial_object_error,float(abs(pos[0]-expected_p).max()))
        maximum_initial_object_q_error=max(maximum_initial_object_q_error,float(min(np.linalg.norm(q[0]-expected_q),np.linalg.norm(q[0]+expected_q))))
    report['initial_source_object_pose_readback']={'maximum_position_error_m':maximum_initial_object_error,'maximum_quaternion_chord_error':maximum_initial_object_q_error,'compared_to':'Original frame zero plus recorded object-only scene calibration','original_scene_translation_m':scene_offset.tolist()}
    assert maximum_initial_object_error<1e-5 and maximum_initial_object_q_error<1e-5,'Physical object initialization differs from authored source state'
    report['initial_measured_object_state']=initial_measured;save()
    observer_paths=list(all_hand_observer.prim_paths);lookup={path:i for i,path in enumerate(observer_paths)}
    observer_palm_indices=[lookup[metadata['actor_prim_paths'][side][side+'_hand_C_MC']] for side in ('left','right')]
    previous_hand_p,previous_hand_q=all_hand_observer.get_world_poses();previous_hand_r=Rotation.from_quat(previous_hand_q[:,[1,2,3,0]]).as_matrix()
    previous_object={name:(np.array(initial_measured[name]['position_m']),Rotation.from_quat(np.array(initial_measured[name]['quaternion_wxyz'])[[1,2,3,0]]).as_matrix()) for name in object_names}
    report['contact_slip_method']='Tangential relative material-point displacement from consecutive actual hand-link/object pose readbacks at PhysX contact points; no commanded-pose proxy'
    report['measurement_schema']='arctic_physical_state_v4'
    report['contact_observer_sha256']=hashlib.sha256(observer_bytes).hexdigest()
    report['normal_force_selection']='Absolute signed normal force; all declared sensor rows'
    report['normal_force_aggregation']='Sum of per-sensor/filter resultant normal-force magnitudes'
    report['contact_sensor_shapes']={}
    for k in range(len(times)-1):
        clock=float(times[k]);end=float(times[k+1]);start=clock
        while clock<end-1e-10:
            step=min(1/240,end-clock);u=(clock+step-start)/(end-start)
            pp=positions[0] if a.held_negative else between_positions(positions[k],positions[k+1],u)
            qq=quaternions[0] if a.held_negative else between_quaternions(quaternions[k],quaternions[k+1],u)
            for name,attr in finger_drives.items():
                reference=finger_references[name][0] if a.held_negative else (1-u)*finger_references[name][k]+u*finger_references[name][k+1]
                attr.Set(float(np.rad2deg(reference)))
                if a.source_finger_velocity_feedforward:
                    derivative=0. if a.held_negative else (finger_references[name][k+1]-finger_references[name][k])/(end-start)
                    velocity_drives[name].Set(float(np.rad2deg(derivative)))
            hands._physics_view.set_kinematic_targets(np.c_[pp,qq[:,1:],qq[:,0]].astype(np.float32),indices)
            sim.simulate(step,clock);sim.fetch_results();clock+=step
            observed_hand_p,observed_hand_q=all_hand_observer.get_world_poses();observed_hand_r=Rotation.from_quat(observed_hand_q[:,[1,2,3,0]]).as_matrix()
            trace['hand_palm_position'].append(observed_hand_p[observer_palm_indices].copy());trace['hand_palm_quaternion_wxyz'].append(observed_hand_q[observer_palm_indices].copy())
            measured={key:[] for key in ('position','quaternion_wxyz','linear_velocity','angular_velocity','hand_force','floor_force','support_force','contact_slip_speed_m_s','contact_slip_observed','support_clearance_m','support_clearance_observed')}
            for name in object_names:
                body=objects[name];pos,q=body.get_world_poses();vel=body.get_velocities()[0]
                force_matrix=np.asarray(body.get_contact_force_matrix(dt=step))
                force=aggregate_normal_force_matrix(force_matrix,len(filters))
                report['contact_sensor_shapes'][name]=int(force_matrix.shape[0])
                measured['position'].append(pos[0]);measured['quaternion_wxyz'].append(q[0]);measured['linear_velocity'].append(vel[:3]);measured['angular_velocity'].append(vel[3:])
                measured['hand_force'].append([float(force[:left_count].sum()),float(force[left_count:len(paths)].sum())]);measured['floor_force'].append(float(force[len(paths)]));measured['support_force'].append(float(force[len(paths)+1:].sum()))
                rotation=Rotation.from_quat(q[0][[1,2,3,0]]).as_matrix();old_p,old_r=previous_object[name]
                slip=[0.,0.];observed=[False,False]
                if np.any(force[:len(paths)]>.005):
                    normal_force,contact_points,contact_normals,_,counts,starts=body.get_contact_force_data(dt=step)
                    normal_force=np.asarray(normal_force).reshape(-1);contact_points=np.asarray(contact_points);contact_normals=np.asarray(contact_normals)
                    counts=np.asarray(counts);starts=np.asarray(starts)
                    for h,path in enumerate(paths):
                        j=lookup[path]
                        value,valid,_=patch_slip(normal_force,contact_points,contact_normals,counts,starts,h,
                            pos[0],rotation,old_p,old_r,observed_hand_p[j],observed_hand_r[j],previous_hand_p[j],previous_hand_r[j],step)
                        if valid:
                            side=0 if h<left_count else 1
                            slip[side]=max(slip[side],value);observed[side]=True
                measured['contact_slip_speed_m_s'].append(slip);measured['contact_slip_observed'].append(observed)
                if a.support_table:
                    world_vertices=collision_vertices[name]@rotation.T+pos[0]
                    measured['support_clearance_m'].append(float(world_vertices[:,2].min()-spec['top_height_m']));measured['support_clearance_observed'].append(True)
                else:measured['support_clearance_m'].append(0.);measured['support_clearance_observed'].append(False)
                previous_object[name]=(pos[0].copy(),rotation.copy())
            rot=Rotation.from_quat(np.asarray(measured['quaternion_wxyz'])[:,[1,2,3,0]])
            relative=(rot[object_names.index('bottom')].inv()*rot[object_names.index('top')]).as_rotvec()
            trace['time'].append(clock);trace['hinge_angle_rad'].append(float(-relative[2]))
            for key,values in measured.items():trace[key].append(values)
            previous_hand_p=observed_hand_p.copy();previous_hand_r=observed_hand_r.copy()
        actual_p,actual_q=hands.get_world_poses()
        maximum_error=max(maximum_error,float(abs(actual_p-pp).max()))
        maximum_q_error=max(maximum_q_error,float(np.minimum(np.linalg.norm(actual_q-qq,axis=-1),np.linalg.norm(actual_q+qq,axis=-1)).max()))
        if fingers:
            fp,fq=fingers.get_world_poses()
            rotations={path:Rotation.from_quat(q[[1,2,3,0]]).as_matrix() for path,q in zip(hands.prim_paths,actual_q)}
            rotations.update({path:Rotation.from_quat(q[[1,2,3,0]]).as_matrix() for path,q in zip(fingers.prim_paths,fq)})
            if physical_palms:
                palm_position,pq=physical_palms.get_world_poses()
                rotations.update({path:Rotation.from_quat(q[[1,2,3,0]]).as_matrix() for path,q in zip(physical_palms.prim_paths,pq)})
                mapping={palm:i for i,proxy in enumerate(hands.prim_paths) for palm in [wrist_proxies[proxy]]}
                commanded_palm_indices=[mapping[path] for path in physical_palms.prim_paths]
                maximum_palm_error=max(maximum_palm_error,float(abs(palm_position-pp[commanded_palm_indices]).max()))
                maximum_palm_q_error=max(maximum_palm_q_error,float(np.minimum(np.linalg.norm(pq-qq[commanded_palm_indices],axis=-1),np.linalg.norm(pq+qq[commanded_palm_indices],axis=-1)).max()))
            observed=[];reference=[]
            for name,(parent,child,zero) in joint_frames.items():
                relative=(rotations[parent]@zero[:3,:3]).T@rotations[child]
                observed.append(float(np.arctan2(relative[1,0],relative[0,0])))
                reference.append(float(finger_references[name][0 if a.held_negative else k+1]))
            executed_finger_values.append(observed);executed_finger_references.append(reference)
        if k%100==0:print('PHYSICAL_FRAME',package['id'],k,len(times),flush=True)
    arrays={key:np.asarray(value) for key,value in trace.items()};arrays['object_names']=np.array(object_names)
    if dock_reference is not None:
        bi=object_names.index('bottom');position_error=np.linalg.norm(arrays['position'][:,bi]-dock_reference[0],axis=1)
        expected=Rotation.from_quat(dock_reference[1][[1,2,3,0]])
        observed=Rotation.from_quat(arrays['quaternion_wxyz'][:,bi][:,[1,2,3,0]])
        angle_error=(expected.inv()*observed).magnitude()
        arrays['base_dock_position_error_m']=position_error;arrays['base_dock_rotation_error_rad']=angle_error
        arrays['base_dock_intact']=(position_error<=.001)&(angle_error<=.01)
        report['passive_appliance_dock'].update(maximum_measured_position_error_m=float(position_error.max()),
            maximum_measured_rotation_error_rad=float(angle_error.max()),actual_state_measured_every_substep=True,
            pose_reference='Authored stationary physical fixture, not the source object trajectory')
    if fingers:
        arrays['finger_joint_names']=np.array(list(joint_frames));arrays['executed_finger_joint_positions_rad_native']=np.array(executed_finger_values)
        arrays['source_finger_joint_references_rad_native']=np.array(executed_finger_references)
        arrays['finger_readback_times_seconds']=times[1:]
        error=arrays['executed_finger_joint_positions_rad_native']-arrays['source_finger_joint_references_rad_native']
        report['source_finger_actual_tracking']={'rmse_rad':float(np.sqrt(np.mean(error**2))),'maximum_error_rad':float(abs(error).max()),
            'samples':len(executed_finger_values),'joint_reference_arrays_modified':False,
            'meaning':'Measured physical execution; URDF torque caps apply, speed-limit enforcement depends on recorded articulated model; source targets unchanged'}
    assert all(np.isfinite(v).all() for v in arrays.values() if v.dtype.kind in 'fci')
    np.savez_compressed(a.output/'private_measured_trace.npz',**arrays)
    force=arrays['hand_force'];angle=arrays['hinge_angle_rad']
    report.update(status='MEASURED_PHYSICAL_CONTACT_REPLAY',source_frames=len(times),substeps=len(arrays['time']),
        native_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
        maximum_source_hand_position_readback_error_m=maximum_error,maximum_source_hand_quaternion_chord_error=maximum_q_error,
        controlled_reference_readback_scope='Kinematic wrist proxies only' if wrist_proxies else 'Kinematic palms only' if fingers else 'All kinematic hand links',
        maximum_physical_source_palm_position_error_m=maximum_palm_error if wrist_proxies else maximum_error,
        maximum_physical_source_palm_quaternion_chord_error=maximum_palm_q_error if wrist_proxies else maximum_q_error,
        contact_samples=int((force>.005).any(axis=(1,2)).sum()),peak_hand_force_N=float(force.max()),
        measured_hinge_min_max_rad=[float(angle.min()),float(angle.max())],
        final_object_position_m=arrays['position'][-1].tolist(),
        measured_trace_sha256=hashlib.sha256((a.output/'private_measured_trace.npz').read_bytes()).hexdigest())
    assert hashlib.sha256((bundle/'motion.npz').read_bytes()).hexdigest()==report['input_motion_sha256']
except Exception:report.update(status='FAIL_MEASUREMENT',error=traceback.format_exc())
finally:
    save();print(json.dumps({k:report.get(k) for k in ('id','status','contact_samples','measured_hinge_min_max_rad','error')}),flush=True)
    app.close()
