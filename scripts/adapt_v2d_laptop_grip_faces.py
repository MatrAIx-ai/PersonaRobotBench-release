"""Explicit G1 laptop handling fixture; source CAD and motion remain archived.

Add two colliding polymer side faces to the native base, outside the lid sweep.
They move only as part of the base rigid body: no hand/object constraint, force
or pose controller. Recompute the base mass, center of mass and inertia for the
added solids. This is an adapted object, not the captured source laptop.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.spatial.transform import Rotation


def combine_inertias(masses,centers,inertias):
    m=np.asarray(masses,float);c=np.asarray(centers,float);inertia=np.asarray(inertias,float)
    if (m.ndim!=1 or c.shape!=(len(m),3) or inertia.shape!=(len(m),3,3)
        or not all(np.isfinite(v).all() for v in (m,c,inertia)) or np.any(m<=0)):
        raise ValueError('Finite positive rigid masses and matching tensors required')
    center=np.average(c,axis=0,weights=m);d=c-center
    tensor=sum(i+w*(np.dot(v,v)*np.eye(3)-np.outer(v,v)) for w,v,i in zip(m,d,inertia))
    if np.linalg.eigvalsh(tensor).min()<=0:raise ValueError('Positive definite aggregate inertia required')
    return float(m.sum()),center,tensor


def adapt(scene,output,*,height=.060,thickness=.025):
    if not np.isfinite([height,thickness]).all() or not .04<=height<=.16 or not .005<=thickness<=.04:
        raise ValueError('Fixture height must be40–160mm and thickness5–40mm')
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf
    from v2d_arctic_policy_reference import verify_inputs,declare_binding
    from v2d_laptop_episode import object_hull_vertices
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    scene=Path(scene).resolve(strict=True);build=json.loads((scene.parent/'build.json').read_text());verify_inputs(build,'laptop')
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Input scene binding differs')
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());body=stage.GetPrimAtPath('/World/object/bottom')
    if UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdGeom.GetStageUpAxis(stage)!='Z':raise ValueError('Meters/Z-up required')
    if not body.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('Native base rigid body missing')
    if stage.GetPrimAtPath(str(body.GetPath())+'/G1GripFaceLeft'):raise ValueError('Do not duplicate fixtures')
    mass_api=UsdPhysics.MassAPI(body);attrs=[mass_api.GetMassAttr(),mass_api.GetCenterOfMassAttr(),mass_api.GetDiagonalInertiaAttr(),mass_api.GetPrincipalAxesAttr()]
    allowed={str(a.GetPath()) for a in attrs}
    frozen={str(a.GetPath()):a.Get() for p in stage.Traverse() for a in p.GetAttributes() if str(a.GetPath()) not in allowed}
    original_prims={str(p.GetPath()):list(p.GetAppliedSchemas()) for p in stage.Traverse()}
    relations={str(r.GetPath()):r.GetTargets() for p in stage.Traverse() for r in p.GetRelationships()}
    old=[a.Get() for a in attrs]
    q=old[3];r=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
    masses=[float(old[0])];centers=[np.asarray(old[1],float)];inertias=[r@np.diag(old[2])@r.T]
    world=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(body)).T
    points=object_hull_vertices(stage,str(body.GetPath()))@world[:3,:3].T+world[:3,3]
    lo,hi=points.min(0),points.max(0)
    dimensions=np.array([thickness,min(.14,float(hi[1]-lo[1])-.02),height])
    if dimensions[1]<=0:raise ValueError('Native base depth too small')
    density=1100.;added_mass=float(np.prod(dimensions)*density);paths=[];solids=[]
    for side,sign in (('Left',-1),('Right',1)):
        position=np.array([lo[0]-.002-dimensions[0]/2 if sign<0 else hi[0]+.002+dimensions[0]/2,
            (lo[1]+hi[1])/2,lo[2]+.001+dimensions[2]/2])
        name=str(body.GetPath())+'/G1GripFace'+side;cube=UsdGeom.Cube.Define(stage,name);cube.CreateSizeAttr(1.)
        target=np.eye(4);target[:3,:3]=np.diag(dimensions);target[:3,3]=position
        cube.AddTransformOp().Set(Gf.Matrix4d((np.linalg.inv(world)@target).T.tolist()))
        cube.CreateDisplayColorAttr([Gf.Vec3f(.95,.42,.06)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath('/World/Materials/ARCTICPolicyContact')),materialPurpose='physics')
        local_center=(np.linalg.inv(world)@np.r_[position,1])[:3]
        rotation=world[:3,:3].T
        box_inertia=added_mass/12*np.diag([dimensions[1]**2+dimensions[2]**2,dimensions[0]**2+dimensions[2]**2,dimensions[0]**2+dimensions[1]**2])
        masses.append(added_mass);centers.append(local_center);inertias.append(rotation@box_inertia@rotation.T)
        paths.append(name);solids.append({'path':name,'world_center_m':position.tolist(),'dimensions_m':dimensions.tolist(),'mass_kg':added_mass})
    mass,center,tensor=combine_inertias(masses,centers,inertias)
    values,axes=np.linalg.eigh(tensor)
    if np.linalg.det(axes)<0:axes[:,0]*=-1
    quat=Rotation.from_matrix(axes).as_quat()
    authored=[mass,Gf.Vec3f(*center),Gf.Vec3f(*values),Gf.Quatf(float(quat[3]),Gf.Vec3f(*quat[:3]))]
    for a,value in zip(attrs,authored):a.Set(value)
    # Compare native arrays directly instead of serializing the entire high-poly
    # robot twice as multi-gigabyte ASCII strings.
    if any(stage.GetAttributeAtPath(path).Get()!=value for path,value in frozen.items()):
        raise ValueError('Unexpected change to a preserved scene attribute')
    if any(list(stage.GetPrimAtPath(path).GetAppliedSchemas())!=schemas for path,schemas in original_prims.items()):
        raise ValueError('Unexpected change to existing prim schemas')
    if any(stage.GetRelationshipAtPath(path).GetTargets()!=targets for path,targets in relations.items()):
        raise ValueError('Unexpected change to existing relationships')
    if {str(p.GetPath()) for p in stage.Traverse()}!=set(original_prims)|set(paths):
        raise ValueError('Unexpected scene topology change')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);target=out/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Baseline changed')
    build.update(status='G1_ADAPTED_LAPTOP_GRIP_FACES_NOT_PHYSICALLY_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),output_scene_sha256=sha(target),
        adapter_sha256=sha(Path(__file__)),adapted_object=True,native_object_geometry_preserved=True,source_geometry_points_preserved=True,
        only_initial_object_transform_edited=False,only_initial_workstation_transforms_edited=False,
        only_initial_robot_arm_pose_edited=False,only_static_robot_startup_properties_edited=False,robot_subtree_unchanged_relative_to_parent=True,
        added_colliding_solids=solids,fixture_density_kg_m3=density,fixture_density_provenance='Authored polymer assumption, not measured source material',
        base_mass_before_kg=float(old[0]),base_mass_after_kg=mass,base_center_of_mass_after_m=center.tolist(),base_inertia_after_kg_m2=tensor.tolist(),
        inertials_provenance='Pinned native URDF plus explicit uniform-density fixture solids; exact parallel-axis aggregate',
        runtime_hand_object_constraints=0,source_motion_modified=False,original_motion_loaded=False,original_motion_modified=False)
    build['object_masses_kg']['bottom']=mass
    (out/'build.json').write_text(json.dumps(build,indent=2)+'\n')
    (out/'articulated_policy_environment_binding.json').write_text(json.dumps(declare_binding(target,'laptop'),indent=2)+'\n')
    return {'status':build['status'],'scene_sha256':sha(target),'base_mass_kg':mass,'added_solids':solids}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',required=True);p.add_argument('--output',required=True)
    p.add_argument('--height',type=float,default=.060,help='Explicit fixture face height in meters')
    p.add_argument('--thickness',type=float,default=.025,help='Explicit fixture face thickness in meters')
    a=p.parse_args();print(json.dumps(adapt(a.scene,a.output,height=a.height,thickness=a.thickness)))
