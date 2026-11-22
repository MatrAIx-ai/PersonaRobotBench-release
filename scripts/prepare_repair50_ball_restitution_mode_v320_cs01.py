"""Explicit object-only contact-combination variant, never hardware calibration.

Retains the existing basketball numeric coefficients and changes restitution
combination to max. PhysX chooses the higher-priority mode (max above min).
The zero-effective-restitution baseline is preserved as a separate control.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[606,607],required=True)
p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
scene=a.preparation/'scene'/str(a.number)
files=[f for f in a.preparation.rglob('*') if f.is_file()];deps={str(f):sha(f) for f in files};deps[str(Path(__file__))]=sha(Path(__file__))
stage=Usd.Stage.Open(Usd.Stage.Open(str(scene/'initial.usdc')).Flatten())
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
oldmaterial,_=UsdShade.MaterialBindingAPI(sphere).ComputeBoundMaterial(materialPurpose='physics')
assert oldmaterial and oldmaterial.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
oldapi=UsdPhysics.MaterialAPI(oldmaterial.GetPrim())
values=dict(static_friction=float(oldapi.GetStaticFrictionAttr().Get()),dynamic_friction=float(oldapi.GetDynamicFrictionAttr().Get()),restitution=float(oldapi.GetRestitutionAttr().Get()))
assert 0<values['restitution']<1
material=UsdShade.Material.Define(stage,'/World/Objects/basketball/ExplicitReboundMaterial')
api=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
api.CreateStaticFrictionAttr(values['static_friction']);api.CreateDynamicFrictionAttr(values['dynamic_friction']);api.CreateRestitutionAttr(values['restitution'])
material.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
material.GetPrim().CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('max')
UsdShade.MaterialBindingAPI.Apply(sphere).Bind(material,materialPurpose='physics')
assert UsdShade.MaterialBindingAPI(sphere).ComputeBoundMaterial(materialPurpose='physics')[0].GetPath()==material.GetPath()
assert all(UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is not False for v in Usd.PrimRange(ball) if v.HasAPI(UsdPhysics.CollisionAPI))
a.output.mkdir(parents=True,exist_ok=False);shutil.copytree(a.preparation/'scene',a.output/'scene')
shutil.copyfile(a.preparation/'finger_adapter.json',a.output/'finger_adapter.json')
stage.GetRootLayer().Export(str(a.output/'scene'/str(a.number)/'initial.usdc'))
variant=dict(name='existing_ball_restitution_max_combination',numeric_ball_coefficients_unchanged=values,restitution_combine_mode='max',baseline_preserved=True,measured_pair_coefficient=False,robot_or_motion_changed=False,source='https://nvidia-omniverse.github.io/PhysX/physx/5.1.0/_build/physx/latest/struct_px_combine_mode.html',scope='Authored contact model; max mode outranks finger min mode; not a measured material-pair coefficient')
fit=json.loads((scene/'fit.json').read_text());fit['explicit_ball_restitution_variant']=variant
(a.output/'scene'/str(a.number)/'fit.json').write_text(json.dumps(fit,indent=2))
assert sha(a.output/'finger_adapter.json')==sha(a.preparation/'finger_adapter.json')
assert sha(a.output/'scene'/str(a.number)/'private_scoring_config.json')==sha(scene/'private_scoring_config.json')
assert all(sha(Path(f))==h for f,h in deps.items())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
parent=json.loads((a.preparation/'report.json').read_text())
report=dict(number=a.number,status='OBJECT_RESTITUTION_COMBINATION_HYPOTHESIS_NOT_TASK_SUCCESS',dependencies=deps,variant=variant,source_motion_sha256=parent['source_motion_sha256'],source_arrays_or_timestamps_modified=False,finger_adapter_sha256=sha(a.output/'finger_adapter.json'),scorer_byte_identical=True,physical_success=False)
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
