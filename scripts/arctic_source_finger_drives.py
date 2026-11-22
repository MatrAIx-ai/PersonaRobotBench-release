"""URDF-bounded physical tracking of archived Sharpa morphology references.

No task-dependent grasp targets, object feedback, or rewritten reference arrays.
Floating palms remain source-driven; the 44 finger joints respond to physics.
"""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

def frame(node):
    m=np.eye(4)
    if node is not None:
        m[:3,3]=[float(v) for v in node.get('xyz','0 0 0').split()]
        m[:3,:3]=Rotation.from_euler('xyz',[float(v) for v in node.get('rpy','0 0 0').split()]).as_matrix()
    return m

def configure(stage,metadata,package,root,articulated=False,stiffness=5.,damping=.05):
    import pyarrow.parquet as pq
    from pxr import UsdPhysics,PhysxSchema,Gf
    assert 0<stiffness<=100 and 0<damping<=1
    audit=json.loads(Path(package['source_audit']).read_text())
    assert hashlib.sha256(Path(package['source_audit']).read_bytes()).hexdigest()==metadata['mapping_audit_sha256']
    assert audit['status']=='PASS_SOURCE_PRESERVATION_AND_MORPHOLOGY_FK' and audit['id']==package['id']
    assert len(audit['processed_files'])==1
    entry=audit['processed_files'][0];file=Path(entry['path'])
    assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['sha256']
    rows=pq.ParquetFile(file).read().to_pylist();assert len(rows)==1;data=rows[0]
    drives={};references={};finger_paths=[];joint_frames={};specs=[];mass_records=[];wrist_proxies={}
    for side in ('left','right'):
        urdf=root/f'work/v2d_runtime_8c778f9/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/urdfs/sharpawave/{side}_sharpa_wave.urdf'
        tree=ET.parse(urdf).getroot();known=metadata['actor_prim_paths'][side]
        parents={j.find('child').get('link'):(j.find('parent').get('link'),j.get('type'),frame(j.find('origin'))) for j in tree.findall('joint')}
        names=data[side+'_robot_finger_joint_names'];q=np.asarray(data['robot_'+side+'_finger_joints'])
        assert q.shape==(metadata['frames'],22)
        for j,name in enumerate(names):references[name]=q[:,j].copy()
        def owner(name):
            offset=np.eye(4)
            while name not in known:
                parent,kind,m=parents[name];assert kind=='fixed';offset=m@offset;name=parent
            return name,offset
        masses={name:[] for name in known}
        for link in tree.findall('link'):
            inertial=link.find('inertial')
            if inertial is None:continue
            name,offset=owner(link.get('name'));local=offset@frame(inertial.find('origin'))
            mass=float(inertial.find('mass').get('value'));i=inertial.find('inertia')
            inertia=np.array([[float(i.get('ixx')),float(i.get('ixy')),float(i.get('ixz'))],
                              [float(i.get('ixy')),float(i.get('iyy')),float(i.get('iyz'))],
                              [float(i.get('ixz')),float(i.get('iyz')),float(i.get('izz'))]])
            masses[name].append((mass,local[:3,3],local[:3,:3]@inertia@local[:3,:3].T))
        for name,items in masses.items():
            assert items;mass=sum(m for m,_,_ in items);assert mass>0
            com=sum(m*c for m,c,_ in items)/mass
            inertia=sum(i+m*(np.eye(3)*np.dot(c-com,c-com)-np.outer(c-com,c-com)) for m,c,i in items)
            eigen,basis=np.linalg.eigh(inertia);assert eigen.min()>0
            if np.linalg.det(basis)<0:basis[:,0]*=-1
            prim=stage.GetPrimAtPath(known[name]);api=UsdPhysics.MassAPI.Apply(prim)
            api.CreateMassAttr(float(mass));api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float,com)))
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,eigen)))
            quat=Rotation.from_matrix(basis).as_quat();api.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))))
            mass_records.append({'body':known[name],'mass_kg':mass,'inertial_sources_merged':len(items),'urdf_sha256':hashlib.sha256(urdf.read_bytes()).hexdigest()})
        for j in tree.findall('joint'):
            if j.get('type')=='fixed':continue
            name=j.get('name');assert name in references
            parent,offset=owner(j.find('parent').get('link'));child=j.find('child').get('link');assert child in known
            zero=offset@frame(j.find('origin'));axis=np.array([float(v) for v in j.find('axis').get('xyz').split()])
            assert np.array_equal(axis,[0,0,1]),'Review non-Z Sharpa axis explicitly'
            joint=UsdPhysics.RevoluteJoint.Define(stage,f'/World/{side}/PhysicalJoints/{name}')
            joint.CreateBody0Rel().SetTargets([known[parent]]);joint.CreateBody1Rel().SetTargets([known[child]])
            joint.CreateAxisAttr('Z');joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,zero[:3,3])))
            quat=Rotation.from_matrix(zero[:3,:3]).as_quat();joint.CreateLocalRot0Attr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*map(float,quat[:3]))))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateLocalRot1Attr(Gf.Quatf(1.));joint.CreateCollisionEnabledAttr(False)
            limit=j.find('limit');lo=float(limit.get('lower'));hi=float(limit.get('upper'));effort=float(limit.get('effort'));velocity=float(limit.get('velocity'))
            assert np.min(references[name])>=lo-1e-5 and np.max(references[name])<=hi+1e-5 and effort>0 and velocity>0
            joint.CreateLowerLimitAttr(float(np.rad2deg(lo)));joint.CreateUpperLimitAttr(float(np.rad2deg(hi)))
            if articulated:
                state=PhysxSchema.JointStateAPI.Apply(joint.GetPrim(),UsdPhysics.Tokens.angular)
                state.CreatePositionAttr(float(np.rad2deg(references[name][0])));state.CreateVelocityAttr(0.)
            PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateMaxJointVelocityAttr(float(np.rad2deg(velocity)))
            drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');drive.CreateTypeAttr('force')
            # USD angular gains are torque/degree; source-controller assumptions
            # below are SI torque/radian. Installed-engine unit probe confirms
            # the conversion for the maximal-coordinate joint fixture.
            drive.CreateStiffnessAttr(float(np.deg2rad(stiffness)));drive.CreateDampingAttr(float(np.deg2rad(damping)));drive.CreateMaxForceAttr(effort)
            drive.CreateTargetPositionAttr(float(np.rad2deg(references[name][0])));drive.CreateTargetVelocityAttr(0.)
            drives[name]=drive.GetTargetPositionAttr();finger_paths.append(known[child]);joint_frames[name]=(known[parent],known[child],zero)
            UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(known[child])).CreateKinematicEnabledAttr(False)
            PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(known[child])).CreateDisableGravityAttr(False)
            specs.append({'joint':name,'max_torque_Nm':effort,'max_velocity_rad_s':velocity,'limits_rad':[lo,hi]})
        if articulated:
            from pxr import UsdGeom
            palm=known[side+'_hand_C_MC'];prim=stage.GetPrimAtPath(palm)
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            UsdPhysics.ArticulationRootAPI.Apply(prim)
            articulation=PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation.CreateEnabledSelfCollisionsAttr(True)
            articulation.CreateSolverPositionIterationCountAttr(16);articulation.CreateSolverVelocityIterationCountAttr(4)
            proxy=f'/World/{side}/SourceWristProxy';xf=UsdGeom.Xform.Define(stage,proxy)
            xf.AddTransformOp().Set(UsdGeom.XformCache().GetLocalToWorldTransform(prim));xf.SetResetXformStack(True)
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(1.)
            mount=UsdPhysics.FixedJoint.Define(stage,f'/World/{side}/SourceWristMount')
            mount.CreateBody0Rel().SetTargets([proxy]);mount.CreateBody1Rel().SetTargets([palm])
            mount.CreateLocalPos0Attr(Gf.Vec3f(0));mount.CreateLocalPos1Attr(Gf.Vec3f(0))
            mount.CreateLocalRot0Attr(Gf.Quatf(1.));mount.CreateLocalRot1Attr(Gf.Quatf(1.))
            mount.CreateExcludeFromArticulationAttr(True);mount.CreateCollisionEnabledAttr(False)
            wrist_proxies[proxy]=palm
    return drives,references,finger_paths,joint_frames,{'mode':'PHYSICAL_URDF_TORQUE_BOUNDED_SOURCE_FINGER_TRACKING',
        'task_dependent_joint_targets':False,'source_reference_frames_modified':False,'source_processed_parquet_sha256':entry['sha256'],
        'stiffness_Nm_per_rad':stiffness,'damping_Nm_s_per_rad':damping,'servo_gains_provenance':'Authored experimental controller assumptions; not measured hardware calibration',
        'raw_USD_stiffness_torque_per_degree':float(np.deg2rad(stiffness)),
        'raw_USD_damping_torque_s_per_degree':float(np.deg2rad(damping)),
        'gain_unit_schema_source':'https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/dev_guide/schemas/usdphysics.html',
        'joint_speed_enforcement':('Reduced-coordinate articulation maxJointVelocity authored from original URDF; measured execution still requires validation' if articulated else 'NOT_CLAIMED: PhysxJointAPI maxJointVelocity is authored from URDF but only enforced for reduced-coordinate articulations; this diagnostic uses independent maximal-coordinate joints'),
        'joint_speed_schema_source':'https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.2/dev_guide/schemas/physxschema.html',
        'urdf_limits':specs,'urdf_masses':mass_records,'connected_link_self_collision':False,'other_robot_colliders_enabled':True,
        'controlled_wrist_proxy_to_source_palm':wrist_proxies,'articulated_finger_model':articulated,
        'initial_joint_positions':'Original native frame zero via JointStateAPI' if articulated else 'Original body poses',
        'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
