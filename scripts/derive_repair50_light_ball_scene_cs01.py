"""Explicit authored mass-only experiment, not captured basketball calibration."""
from pathlib import Path
import argparse, hashlib, json, shutil
from pxr import Usd, UsdPhysics, Gf
from fit_racket_scene_objects import fingerprint

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--mass-kg',type=float,required=True)
p.add_argument('--static-friction',type=float,help='Separate explicit ball contact-coating diagnostic');a=p.parse_args()
assert .01<=a.mass_kg<=.6 and not a.output.exists()
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input/'initial.usdc')).Flatten());robot=fingerprint(stage)
ball=stage.GetPrimAtPath('/World/Objects/basketball');api=UsdPhysics.MassAPI(ball)
previous=float(api.GetMassAttr().Get());assert previous>0
old_inertia=api.GetDiagonalInertiaAttr().Get()
if api.GetDiagonalInertiaAttr().HasAuthoredValueOpinion() and old_inertia is not None:
    api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(x)*a.mass_kg/previous for x in old_inertia]))
api.GetMassAttr().Set(a.mass_kg)
assert fingerprint(stage)==robot
metadata=json.loads((a.input/'fit.json').read_text())
metadata['authored_mass_only_experiment']=dict(old_mass_kg=previous,new_mass_kg=a.mass_kg,
    angular_inertia_mass_ratio=a.mass_kg/previous,geometry_pose_material_velocity_and_robot_unchanged=True,
    provenance='Authored lightweight practice-ball diagnostic; no captured mass measurement, not default dataset model',
    source_arrays_or_timestamps_modified=False,physical_success='NOT_VALIDATED')
if a.static_friction is not None:
    from pxr import Sdf
    assert .1<=a.static_friction<=1.5
    material=stage.GetPrimAtPath('/World/Objects/basketball/ContactMaterial')
    assert material.HasAPI(UsdPhysics.MaterialAPI)
    physics=UsdPhysics.MaterialAPI(material)
    old_static=physics.GetStaticFrictionAttr().Get();old_dynamic=physics.GetDynamicFrictionAttr().Get()
    physics.GetStaticFrictionAttr().Set(a.static_friction);physics.GetDynamicFrictionAttr().Set(a.static_friction*.9)
    material.CreateAttribute('physxMaterial:frictionCombineMode',Sdf.ValueTypeNames.Token).Set('max')
    metadata['authored_ball_contact_friction']=dict(previous_static=old_static,previous_dynamic=old_dynamic,
        static_friction=a.static_friction,dynamic_friction=a.static_friction*.9,combine_mode='max',
        provenance='Explicit uncalibrated ball coating diagnostic; not source-captured material properties',
        source_body_or_clock_modified=False,physical_success='NOT_VALIDATED')
a.output.mkdir(parents=True);stage.GetRootLayer().Export(str(a.output/'initial.usdc'))
(a.output/'fit.json').write_text(json.dumps(metadata,indent=2))
for name in ['private_scoring_config.json','clearance_report.json']:
    shutil.copy2(a.input/name,a.output/name)
    assert hashlib.sha256((a.input/name).read_bytes()).digest()==hashlib.sha256((a.output/name).read_bytes()).digest()
print(json.dumps(metadata['authored_mass_only_experiment']))
