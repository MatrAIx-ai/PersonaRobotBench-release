"""Build a private full-G1 task scene from preserved ARCTIC object geometry.

This is a new policy environment, not original-motion replay. Only an initial
object configuration is taken from the private source scene. Archived arrays
and timestamps are not read as commands, edited or redistributed. The source
asset must already be available under the user's research authorization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def build(source, urdf, fixture, output, *, object_frame='laptop_canonical', placement='legacy_hinge',camera_target_z=-.3):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf

    source, urdf, fixture = (Path(p).resolve(strict=True) for p in (source, urdf, fixture))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    hashes = {str(p): sha(p) for p in (source, urdf, fixture)}
    src = Usd.Stage.Open(str(source))
    base = Usd.Stage.Open(str(fixture))
    assert src and base
    assert UsdGeom.GetStageMetersPerUnit(src) == UsdGeom.GetStageMetersPerUnit(base) == 1
    assert UsdGeom.GetStageUpAxis(src) == UsdGeom.GetStageUpAxis(base) == 'Z'
    # Resolve the authored fixture in its original directory before flattening.
    stage = Usd.Stage.Open(base.Flatten())
    stage.RemovePrim('/World/Objects')
    world = stage.GetPrimAtPath('/World/Robot')
    assert world
    for prim in list(Usd.PrimRange(world)):
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            if not joint.GetBody0Rel().GetTargets():
                stage.RemovePrim(prim.GetPath())
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/World/Robot/pelvis'))
    for prim in Usd.PrimRange(world):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.CreateAttribute('physxRigidBody:disableGravity',Sdf.ValueTypeNames.Bool).Set(False)
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
    # Copy only the object subtree; no human/robot motion or source backdrop.
    src_layer = src.Flatten()
    assert Sdf.CopySpec(src_layer, '/World/object', stage.GetRootLayer(), '/World/object')
    cache = UsdGeom.XformCache(Usd.TimeCode(0))
    original = {name: cache.GetLocalToWorldTransform(src.GetPrimAtPath('/World/object/'+name))
                for name in ('bottom', 'top')}
    rb, rt = [Rotation.from_matrix(np.asarray(original[n])[:3,:3].T) for n in ('bottom','top')]
    relative = rb.inv()*rt
    # Laptop CAD's bottom rests with local -Y upward (confirmed against the
    # released source pose). Mapping +Y upward puts the lid under the base.
    # The right-handed conversion also maps local +Z to world -X, so the
    # source negative-Z opening direction raises the lid above the desk.
    rotation = Rotation.from_matrix(np.array([[0,0,-1],[1,0,0],[0,-1,0]], float))
    yaw=0.
    if object_frame in ('reference_pose','reference_handle_facing_robot'):
        rotation=rb
        if object_frame=='reference_handle_facing_robot':
            mesh=UsdGeom.Mesh(src.GetPrimAtPath('/World/object/top/Geometry'))
            local=np.asarray(cache.ComputeRelativeTransform(mesh.GetPrim(),src.GetPrimAtPath('/World/object/top'))[0])
            points=np.asarray(mesh.GetPointsAttr().Get(0))@local[:3,:3]+local[3,:3]
            radial_local=points.mean(0);radial_local[2]=0.  # Remove displacement along the hinge axis.
            radial=rt.apply(radial_local)
            if np.linalg.norm(radial[:2])<.001:raise ValueError('No unambiguous horizontal handle direction; explicit frame review required')
            yaw=float(-np.pi/2-np.arctan2(radial[1],radial[0]))
            yaw=float((yaw+np.pi)%(2*np.pi)-np.pi)
            rotation=Rotation.from_euler('z',yaw)*rb
    elif object_frame!='laptop_canonical':raise ValueError('Unknown object frame adapter')
    tree = ET.parse(urdf).getroot()
    links = {node.get('name'): node for node in tree.findall('link')}
    joint_xml = tree.find('joint')
    assert joint_xml.find('axis').get('xyz') == '0 0 -1'
    if urdf.stem not in ('laptop','box','capsulemachine','ketchup'):raise ValueError('Unsupported articulated source object')
    if urdf.stem!='laptop' and object_frame not in ('reference_pose','reference_handle_facing_robot'):
        raise ValueError('Other object classes need their explicit reference-pose frame adapter')
    if joint_xml.get('type')!='revolute':raise ValueError('This builder requires a revolute source joint')
    object_prim = stage.GetPrimAtPath('/World/object')
    # Released preview uses a typeless grouping prim. USD ignores xform ops
    # on that prim until it has an Xform type; otherwise placement silently
    # leaves the object at the world origin instead of on the desk.
    object_prim.SetTypeName('Xform')
    material=UsdShade.Material.Define(stage,'/World/Materials/ARCTICPolicyContact')
    contact=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(.7);contact.CreateDynamicFrictionAttr(.5)
    contact.CreateRestitutionAttr(.01)
    for prim in Usd.PrimRange(object_prim):
        for attr in prim.GetAttributes():
            samples = attr.GetTimeSamples()
            if samples:
                value = attr.Get(Usd.TimeCode(0))
                attr.Clear(); attr.Set(value)
    UsdGeom.Xformable(object_prim).MakeMatrixXform().Set(Gf.Matrix4d(1))
    masses = {}
    for name, r in (('bottom',rotation), ('top',rotation*relative)):
        prim = stage.GetPrimAtPath('/World/object/'+name)
        M = np.eye(4); M[:3,:3] = r.as_matrix().T
        xf = UsdGeom.Xformable(prim); xf.MakeMatrixXform().Set(Gf.Matrix4d(M.tolist()))
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(False)
        prim.AddAppliedSchema('PhysxRigidBodyAPI')
        prim.CreateAttribute('physxRigidBody:sleepThreshold',Sdf.ValueTypeNames.Float).Set(0.)
        prim.CreateAttribute('physxRigidBody:disableGravity',Sdf.ValueTypeNames.Bool).Set(False)
        inertial = links[name].find('inertial'); mass = UsdPhysics.MassAPI.Apply(prim)
        masses[name] = float(inertial.find('mass').get('value'))
        mass.CreateMassAttr(masses[name])
        origin = inertial.find('origin')
        xyz = np.array([float(v) for v in origin.get('xyz','0 0 0').split()])
        rpy = [float(v) for v in origin.get('rpy','0 0 0').split()]
        tensor = inertial.find('inertia')
        I = np.array([
            [float(tensor.get('ixx')),float(tensor.get('ixy')),float(tensor.get('ixz'))],
            [float(tensor.get('ixy')),float(tensor.get('iyy')),float(tensor.get('iyz'))],
            [float(tensor.get('ixz')),float(tensor.get('iyz')),float(tensor.get('izz'))]])
        R = Rotation.from_euler('xyz',rpy).as_matrix()
        eigen, axes = np.linalg.eigh(R@I@R.T); assert eigen.min()>0
        if np.linalg.det(axes)<0: axes[:,0]*=-1
        q = Rotation.from_matrix(axes).as_quat()
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float,xyz)))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,eigen)))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
        mesh = stage.GetPrimAtPath('/World/object/'+name+'/Geometry')
        assert mesh.IsA(UsdGeom.Mesh)
        assert np.array_equal(np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()),
                              np.asarray(UsdGeom.Mesh(src.GetPrimAtPath(mesh.GetPath())).GetPointsAttr().Get(0)))
        UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr('convexHull')
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material,materialPurpose='physics')
        assert UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial('physics')[0].GetPath()==material.GetPath()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','proxy'], False, True)
    desk = stage.GetPrimAtPath('/World/Desk')
    xcache=UsdGeom.XformCache()
    def world_vertices(mesh):
        points=np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get());matrix=np.asarray(xcache.GetLocalToWorldTransform(mesh))
        return points@matrix[:3,:3]+matrix[3,:3]
    tabletop=stage.GetPrimAtPath('/World/Desk/Model/Collision_00')
    top=float(world_vertices(tabletop)[:,2].max()) if tabletop and tabletop.IsA(UsdGeom.Mesh) else float(bbox.ComputeWorldBound(desk).ComputeAlignedBox().GetMax()[2])
    vertices={name:world_vertices(stage.GetPrimAtPath('/World/object/'+name+'/Geometry')) for name in ('bottom','top')}
    part_low={name:float(value[:,2].min()) for name,value in vertices.items()};low=min(part_low.values())
    if part_low['bottom']>part_low['top']+.001:
        raise ValueError('Initial configuration would rest on the lid; fit another declared scene configuration')
    shift = Gf.Vec3d(0,-.12,top+.004-low)
    if placement in ('centered','front_supported'):
        points=np.concatenate(list(vertices.values()));center=(points.min(0)+points.max(0))/2
        shift=Gf.Vec3d(float(-center[0]),float(-.12-center[1]),top+.004-low)
        if placement=='front_supported':
            if tabletop and tabletop.IsA(UsdGeom.Mesh):table_points=world_vertices(tabletop);front,back=table_points[:,1].min(),table_points[:,1].max()
            else:bounds=bbox.ComputeWorldBound(desk).ComputeAlignedBox();front,back=bounds.GetMin()[1],bounds.GetMax()[1]
            shift=Gf.Vec3d(float(-center[0]),float(front+.03-points[:,1].min()),top+.004-low)
            if float(points[:,1].max()+shift[1])>back-.03:raise ValueError('Object cannot fit tabletop with declared3cm front/back margins')
    elif placement!='legacy_hinge':raise ValueError('Unknown placement adapter')
    UsdGeom.Xformable(object_prim).MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(shift))
    actual=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/object/bottom')).ExtractTranslation()
    assert np.allclose(np.asarray(actual),np.asarray(shift),atol=1e-9), (actual,shift)
    hinge = UsdPhysics.RevoluteJoint.Define(stage,'/World/object/PhysicalHinge')
    hinge.CreateBody0Rel().SetTargets(['/World/object/bottom'])
    hinge.CreateBody1Rel().SetTargets(['/World/object/top'])
    hinge.CreateAxisAttr('Z'); hinge.CreateLocalPos0Attr(Gf.Vec3f(0)); hinge.CreateLocalPos1Attr(Gf.Vec3f(0))
    limit = joint_xml.find('limit')
    # URDF axis is -Z; USD joint is +Z, so reverse the limit interval.
    hinge.CreateLowerLimitAttr(float(-np.rad2deg(float(limit.get('upper')))))
    hinge.CreateUpperLimitAttr(float(-np.rad2deg(float(limit.get('lower')))))
    hinge.CreateCollisionEnabledAttr(False)
    dynamics=joint_xml.find('dynamics')
    damping=float(dynamics.get('damping','0')) if dynamics is not None else 0.
    friction=float(dynamics.get('friction','0')) if dynamics is not None else 0.
    hinge.GetPrim().CreateAttribute('physxJoint:jointFriction',Sdf.ValueTypeNames.Float).Set(friction)
    if damping:
        drive=UsdPhysics.DriveAPI.Apply(hinge.GetPrim(),'angular')
        drive.CreateStiffnessAttr(0.); drive.CreateDampingAttr(float(np.deg2rad(damping)))
        drive.CreateTargetVelocityAttr(0.); drive.CreateMaxForceAttr(float(limit.get('effort')))
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath('/World/object/bottom'))
    base_body=stage.GetPrimAtPath('/World/object/bottom')
    base_body.AddAppliedSchema('PhysxArticulationAPI')
    base_body.CreateAttribute('physxArticulation:sleepThreshold',Sdf.ValueTypeNames.Float).Set(0.)
    camera=UsdGeom.Camera.Define(stage,'/World/Robot/torso_link/PolicyCamera')
    if not -.3<=camera_target_z<=.2:raise ValueError('Camera target must be an explicit bounded torso-frame height')
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.08,0,.35),Gf.Vec3d(.6,0,camera_target_z),Gf.Vec3d(0,0,1)).GetInverse())
    camera.CreateFocalLengthAttr(14.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100.))
    scene = output/'initial.usdc'; stage.Export(str(scene))
    assert all(sha(Path(path)) == digest for path,digest in hashes.items())
    report = {'status':'BUILT_NOT_PHYSICALLY_VERIFIED', 'scope':__doc__, 'input_sha256':hashes,
        'output_scene_sha256':sha(scene), 'source_geometry_points_preserved':True,
        'source_initial_relative_orientation_preserved':True,'source_motion_modified':False,
        'object_class':urdf.stem,'object_frame_adapter':object_frame,'placement_adapter':placement,
        'reference_pose_additional_world_yaw_deg':float(np.rad2deg(yaw)),
        'robot':'Unitree G1','base_mode':'mobile','object_masses_kg':masses,
        'inertials_provenance':'Pinned upstream simulated URDF; not captured-object measurements',
        'passive_hinge_urdf_parameters':{'damping':damping,'friction':friction,'active_object_motor':False},
        'contact_material':{'path':str(material.GetPath()),'static_friction':.7,'dynamic_friction':.5,'restitution':.01,
                            'provenance':'Shared authored contact assumption, not measured captured-object material'},
        'policy_camera':{'path':str(camera.GetPath()),'mount':'robot torso','eye_local_m':[.08,0,.35],
            'target_local_m':[.6,0,camera_target_z],'calibration':'authored approximate; image and frustum verification pending'},
        'object_contact_observation':'Object rigid-body and articulation sleep disabled for continuous contact telemetry; verification pending',
        'collision_approximation':'per-part convexHull; hinge-linked part pair excluded',
        'initial_object_frame_conversion':rotation.as_matrix().tolist(),'object_translation_m':list(shift),
        'measured_initial_bottom_world_translation_m':list(actual),
        'initial_part_lowest_z_m':{name:z+float(shift[2]) for name,z in part_low.items()},
        'initial_placement':'4mm above tabletop collision vertices (fallback conservative desk bounds for nonmesh fixtures); object height/centering use actual transformed vertices. Physical validation pending.',
        'source_replay':False,'policy_episode':False,'task_success':'NOT_EVALUATED',
        'persona_success':'NOT_EVALUATED','physical_quality':'NOT_EVALUATED'}
    (output/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','urdf','fixture','output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--object-frame',choices=('laptop_canonical','reference_pose','reference_handle_facing_robot'),default='laptop_canonical')
    p.add_argument('--placement',choices=('legacy_hinge','centered','front_supported'),default='legacy_hinge')
    p.add_argument('--camera-target-z',type=float,default=-.3)
    a=p.parse_args(); build(a.source,a.urdf,a.fixture,a.output,object_frame=a.object_frame,placement=a.placement,camera_target_z=a.camera_target_z)
