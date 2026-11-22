"""Build an explicitly derived G1 grip-rail object, preserving native CAD.

Visible compound collision rails are part of the existing dynamic base body.
Added ABS mass/inertia are accounted for; no holding constraint, actuator,
gravity change or robot edit is added. Native scenes/motion stay untouched.
This adapter is not a source-motion or persona-success certificate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def build(scene,output):
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Sdf
    scene=Path(scene).resolve(strict=True);output=Path(output).resolve()
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=json.loads((scene.parent/'build.json').read_text());assert sha(scene)==report['output_scene_sha256']
    if not any(Path(k).name=='capsulemachine.urdf' for k in report['input_sha256']):raise ValueError('Capsule-machine source asset required')
    output.mkdir(parents=True,exist_ok=False);stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten())
    if stage.GetPrimAtPath('/World/object/bottom/G1GripRails'):raise ValueError('Use a native parent; do not compound an existing adapter mass budget')
    def signature(path):
        layer=Sdf.Layer.CreateAnonymous();assert Sdf.CopySpec(stage.GetRootLayer(),path,layer,'/Frozen');return layer.ExportToString()
    protected=['/World/Robot','/World/object/bottom/Geometry','/World/object/top/Geometry']
    before={p:signature(p) for p in protected};cache=UsdGeom.XformCache()
    body=stage.GetPrimAtPath('/World/object/bottom');body_world=np.asarray(cache.GetLocalToWorldTransform(body)).T
    assert np.allclose(body_world[:3,:3].T@body_world[:3,:3],np.eye(3),atol=1e-5)
    inverse=np.linalg.inv(body_world);mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/object/bottom/Geometry'))
    transform=np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()))
    v=np.asarray(mesh.GetPointsAttr().Get())@transform[:3,:3]+transform[3,:3]
    low,high=v.min(0),v.max(0);center=(low+high)/2;half=(high[0]-low[0])/2
    mass_api=UsdPhysics.MassAPI(body);original_mass=float(mass_api.GetMassAttr().Get());original_com=np.asarray(mass_api.GetCenterOfMassAttr().Get())
    q=mass_api.GetPrincipalAxesAttr().Get();r=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
    original_inertia=r@np.diag(mass_api.GetDiagonalInertiaAttr().Get())@r.T
    density=1050.;pieces=[];material=UsdShade.Material(stage.GetPrimAtPath('/World/Materials/ARCTICPolicyContact'))
    assert material
    UsdGeom.Xform.Define(stage,'/World/object/bottom/G1GripRails')
    for side in (-1,1):
        for label,offset,dimensions in [('side',np.array([side*(half+.002),0.,.012]),[.012,.13,.087]),
                                        ('lower_ledge',np.array([side*(half+.015),0.,-.010]),[.040,.14,.008]),
                                        ('upper_ledge',np.array([side*(half+.015),0.,.047]),[.040,.14,.008])]:
            name=('Left' if side<0 else 'Right')+'_'+label
            cube=UsdGeom.Cube.Define(stage,'/World/object/bottom/G1GripRails/'+name);cube.CreateSizeAttr(1.)
            cube.CreateDisplayColorAttr([Gf.Vec3f(.18,.20,.23)])
            world=np.eye(4);world[:3,:3]=np.diag(dimensions);world[:3,3]=center+offset
            local=inverse@world;UsdGeom.Xformable(cube).MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material,materialPurpose='physics')
            m=density*float(np.prod(dimensions));c=local[:3,3];orientation=inverse[:3,:3]
            dx,dy,dz=dimensions;inertia=orientation@np.diag([m*(dy*dy+dz*dz)/12,m*(dx*dx+dz*dz)/12,m*(dx*dx+dy*dy)/12])@orientation.T
            pieces.append({'path':str(cube.GetPath()),'mass_kg':m,'center_body_m':c.tolist(),'dimensions_m':dimensions,'inertia_body':inertia.tolist()})
    total=original_mass+sum(p['mass_kg'] for p in pieces)
    com=(original_mass*original_com+sum(p['mass_kg']*np.array(p['center_body_m']) for p in pieces))/total
    def shift(d):return np.dot(d,d)*np.eye(3)-np.outer(d,d)
    inertia=original_inertia+original_mass*shift(original_com-com)
    for p in pieces:inertia+=np.array(p['inertia_body'])+p['mass_kg']*shift(np.array(p['center_body_m'])-com)
    values,axes=np.linalg.eigh(inertia);assert np.all(values>0)
    if np.linalg.det(axes)<0:axes[:,0]*=-1
    q=Rotation.from_matrix(axes).as_quat();mass_api.CreateMassAttr(total);mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float,com)))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,values)));mass_api.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
    assert all(signature(p)==before[p] for p in protected)
    target=output/'initial.usdc';stage.Export(str(target));assert sha(scene)==report['output_scene_sha256']
    report.update(status='EXPLICIT_G1_GRIP_RAIL_ADAPTER_NOT_PHYSICALLY_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
                  output_scene_sha256=sha(target),native_CAD_geometry_and_robot_unchanged=True,source_motion_modified=False,
                  policy_binding_status='NOT_REGISTERED_AUXILIARY_VARIANT_ONLY',
                  adapter={'label':'G1 grip-rail adapted capsule-machine base','density_kg_m3':density,'pieces':pieces,
                           'original_base_mass_kg':original_mass,'adapted_base_mass_kg':total,'adapted_base_com_m':com.tolist(),
                           'source_geometry_unchanged':True,'added_constraints':0,'native_source_acceptance_claimed':False})
    (output/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=build(a.scene,a.output);print(json.dumps({'status':r['status'],'mass_kg':r['adapter']['adapted_base_mass_kg']}))
