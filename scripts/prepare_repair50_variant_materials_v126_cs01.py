"""Self-contained authored basketball/floor material experiment, no motion edits.

Preserve the existing ball coefficient while preventing default averaging with
the low-restitution floor and elastic reflection against the soft gripper.
Not a measured source parameter, FIBA certification, or task success claim.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf
from fit_racket_scene_objects import fingerprint
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[606,607],required=True)
p.add_argument('--variant',choices=['canonical','g1-miniature'],required=True)
p.add_argument('--preparation',type=Path,required=True)
p.add_argument('--fingers',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
refs,record=load_adapter(a.fingers,source,digest,a.number)
baseline,_=load_adapter(a.preparation/'finger_adapter.json',source,digest,a.number)
assert refs[0]==baseline[0] and record['finger_drive_preload_rad']=={}
src=a.preparation/'scene'/f'{a.number:03d}'
paths=(motion,a.fingers,a.preparation/'report.json',src/'initial.usdc',src/'private_scoring_config.json',src/'fit.json')
deps={str(p):sha(p) for p in paths}
stage=Usd.Stage.Open(Usd.Stage.Open(str(src/'initial.usdc')).Flatten());before=fingerprint(stage)
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(p for p in Usd.PrimRange(ball) if p.IsA(UsdGeom.Sphere))
floor=stage.GetPrimAtPath('/World/Floor')
assert sphere.HasAPI(UsdPhysics.CollisionAPI) and floor.HasAPI(UsdPhysics.CollisionAPI)
radius=.105 if a.variant=='canonical' else .06
mass=.6 if a.variant=='canonical' else .6*(.06/.105)**3
assert abs(UsdGeom.Sphere(sphere).GetRadiusAttr().Get()-radius)<1e-8
assert abs(UsdPhysics.MassAPI(ball).GetMassAttr().Get()-mass)<1e-6
if a.variant=='g1-miniature':
    assert json.loads((src/'fit.json').read_text())['g1_ball_variant']['name']=='g1_adapted_miniature_ball'

prior={}
materials={}
for label,prim in [('ball',sphere),('floor',floor)]:
    bound,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
    assert bound and bound.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
    api=UsdPhysics.MaterialAPI(bound.GetPrim())
    prior[label]=dict(path=str(bound.GetPath()),static_friction=api.GetStaticFrictionAttr().Get(),
        dynamic_friction=api.GetDynamicFrictionAttr().Get(),restitution=api.GetRestitutionAttr().Get(),
        restitution_combine_authored=bound.GetPrim().GetAttribute('physxMaterial:restitutionCombineMode').Get()
        if bound.GetPrim().HasAttribute('physxMaterial:restitutionCombineMode') else None)
    dest=('/World/Objects/basketball' if label=='ball' else '/World/Floor')+'/PairContactMaterial'
    assert not stage.GetPrimAtPath(dest)
    assert Sdf.CopySpec(stage.GetRootLayer(),bound.GetPath(),stage.GetRootLayer(),dest)
    material=UsdShade.Material(stage.GetPrimAtPath(dest));materials[label]=material
    prim_mat=material.GetPrim();prim_mat.AddAppliedSchema('PhysxMaterialAPI')
    prim_mat.CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('min')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose='physics')
coefficient=float(prior['ball']['restitution']);assert 0<coefficient<1
UsdPhysics.MaterialAPI(materials['floor'].GetPrim()).CreateRestitutionAttr(coefficient)
assert fingerprint(stage)==before
for label,prim in [('ball',sphere),('floor',floor)]:
    actual,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
    assert actual.GetPath()==materials[label].GetPath()
    assert abs(UsdPhysics.MaterialAPI(actual.GetPrim()).GetRestitutionAttr().Get()-coefficient)<1e-8
    assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
assert all(sha(Path(p))==s for p,s in deps.items())
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
(a.output/'finger_adapter.json').write_bytes(a.fingers.read_bytes())
out=a.output/'scene'/f'{a.number:03d}';out.mkdir(parents=True)
stage.GetRootLayer().Export(str(out/'initial.usdc'))
(out/'private_scoring_config.json').write_bytes((src/'private_scoring_config.json').read_bytes())
fit=json.loads((src/'fit.json').read_text())
fit['pairwise_material_experiment']=dict(prior=prior,effective_ball_floor_restitution=coefficient,
    combine='min',ball_restitution_or_friction_changed=False,floor_friction_changed=False,
    soft_gripper_restitution_remains_low=True,source_motion_or_clock_modified=False,
    purpose='Preserve authored basketball ground rebound while allowing low-restitution hand contact',
    provenance='Authored scene parameter assumption; not measured source material or FIBA certification',
    self_contained_bindings={k:str(v.GetPath()) for k,v in materials.items()},physical_success='NOT_VALIDATED')
(out/'fit.json').write_text(json.dumps(fit,indent=2))
report=dict(number=a.number,scene_variant=a.variant,status='SCENE_MATERIAL_VARIANT_PHYSICS_REQUIRED',dependencies=deps,
    source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,
    robot_prims_changed=False,object_mass_radius_or_initial_pose_changed=False,
    finger_adapter_sha256=sha(a.fingers),scene_sha256=sha(out/'initial.usdc'),
    material_experiment=fit['pairwise_material_experiment'],physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
