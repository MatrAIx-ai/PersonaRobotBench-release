"""Separate ball/floor and ball/gripper impact responses, scene-only variant.

Previous max restitution made soft hand contact rebound like the floor. Using
min with an explicit floor partner retains the original ball-floor coefficient
while allowing the existing low-restitution gripper to absorb grasp impacts.
These remain authored material assumptions, not source measurements.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf
from fit_racket_scene_objects import fingerprint

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input/'initial.usdc')).Flatten());before=fingerprint(stage)
ball=stage.GetPrimAtPath('/World/Objects/basketball');material=stage.GetPrimAtPath('/World/Objects/basketball/ContactMaterial')
assert material.HasAPI(UsdPhysics.MaterialAPI)
coefficient=float(UsdPhysics.MaterialAPI(material).GetRestitutionAttr().Get());assert 0<coefficient<1
material.CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('min')
material.AddAppliedSchema('PhysxMaterialAPI')
floor=stage.GetPrimAtPath('/World/Floor');partner=UsdShade.Material.Define(stage,'/World/Floor/ContactMaterial')
api=UsdPhysics.MaterialAPI.Apply(partner.GetPrim());api.CreateStaticFrictionAttr(.7);api.CreateDynamicFrictionAttr(.5);api.CreateRestitutionAttr(coefficient)
partner.GetPrim().AddAppliedSchema('PhysxMaterialAPI')
partner.GetPrim().CreateAttribute('physxMaterial:restitutionCombineMode',Sdf.ValueTypeNames.Token).Set('min')
UsdShade.MaterialBindingAPI.Apply(floor).Bind(partner,materialPurpose='physics')
assert fingerprint(stage)==before
metadata=json.loads((a.input/'fit.json').read_text())
metadata['pairwise_material_variant']=dict(provenance='Authored contact-material assumptions; not captured measurements',
    ball_restitution_unchanged=coefficient,old_floor_restitution=.05,old_combine='max',new_combine='min',
    new_floor_partner_restitution=coefficient,effective_ball_floor_restitution_unchanged=coefficient,
    purpose='Keep ground rebound while avoiding elastic reflection at the existing soft gripper',
    robot_prims_changed=False,source_arrays_or_timestamps_changed=False,object_runtime_commands=0,physical_success='NOT_VALIDATED')
a.output.mkdir(parents=True,exist_ok=False);stage.GetRootLayer().Export(str(a.output/'initial.usdc'))
(a.output/'fit.json').write_text(json.dumps(metadata,indent=2));shutil.copy2(a.input/'private_scoring_config.json',a.output/'private_scoring_config.json')
assert hashlib.sha256((a.input/'private_scoring_config.json').read_bytes()).hexdigest()==hashlib.sha256((a.output/'private_scoring_config.json').read_bytes()).hexdigest()
print(json.dumps(metadata['pairwise_material_variant']))
