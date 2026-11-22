"""Explicit opt-in G1 miniature hollow training-ball material hypothesis.

No standard-ball results are replaced. Geometry, motion, fingers, clocks,
contact materials and scorer remain byte-identical except scene mass/inertia.
Shell thickness and polymer density are authored, not source measurements.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
from pxr import Usd,UsdPhysics,UsdGeom,Gf
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[606,607],required=True);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
inputs=[f for f in a.preparation.rglob('*') if f.is_file()]
deps={str(f):sha(f) for f in inputs}
parent=json.loads((a.preparation/'report.json').read_text());assert parent['number']==a.number
src=a.preparation/f'scene/{a.number}';stage=Usd.Stage.Open(str(src/'initial.usdc'))
ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get());assert .025<=radius<=.06
outer=radius;inner=outer-.0005;density=1000.
mass=4*np.pi/3*density*(outer**3-inner**3)
inertia=.4*mass*(outer**5-inner**5)/(outer**3-inner**3)
api=UsdPhysics.MassAPI(ball);old_mass=float(api.GetMassAttr().Get())
api.CreateMassAttr(mass);api.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia))
assert not UsdPhysics.RigidBodyAPI(ball).GetKinematicEnabledAttr().Get()
colliders=[v for v in stage.Traverse() if v.HasAPI(UsdPhysics.CollisionAPI)]
before={str(v.GetPath()):UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() for v in colliders}
assert UsdPhysics.CollisionAPI(sphere).GetCollisionEnabledAttr().Get() is not False
a.output.mkdir(parents=True,exist_ok=False);shutil.copytree(a.preparation/'scene',a.output/'scene')
shutil.copyfile(a.preparation/'finger_adapter.json',a.output/'finger_adapter.json')
stage.GetRootLayer().Export(str(a.output/f'scene/{a.number}/initial.usdc'))
fit=json.loads((src/'fit.json').read_text())
variant=dict(name='g1_miniature_hollow_training_ball',authorization='Separate G1 adapted small-ball variant explicitly authorized; canonical controls retained',
    radius_m=outer,wall_thickness_m=.0005,assumed_shell_density_kg_m3=density,mass_kg=mass,diagonal_inertia_kg_m2=[inertia]*3,
    mass_rule='Uniform hollow polymer sphere; authored500micrometre shell and1000kg/m3 density, not measured source material',
    inertia_rule='I=2/5*m*(Ro^5-Ri^5)/(Ro^3-Ri^3)',original_motion_or_timestamps_modified=False,
    parent_variant_replaced=False,source_orientation_tracking='NOT_ACCEPTED',physical_success='NOT_VALIDATED')
fit['lightweight_material_variant']=variant
(a.output/f'scene/{a.number}/fit.json').write_text(json.dumps(fit,indent=2))
out=Usd.Stage.Open(str(a.output/f'scene/{a.number}/initial.usdc'))
assert before=={str(v.GetPath()):UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() for v in out.Traverse() if v.HasAPI(UsdPhysics.CollisionAPI)}
assert sha(a.output/'finger_adapter.json')==sha(a.preparation/'finger_adapter.json')
assert sha(a.output/f'scene/{a.number}/private_scoring_config.json')==sha(src/'private_scoring_config.json')
assert all(sha(Path(f))==h for f,h in deps.items())
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
r=dict(number=a.number,status='AUTHORED_HOLLOW_MATERIAL_HYPOTHESIS_NOT_SUCCESS',dependencies=deps,variant=variant,
    parent_mass_kg=old_mass,source_motion_sha256=parent.get('source_motion_sha256'),source_arrays_or_timestamps_modified=False,
    source_and_adapter_arrays_changed=False,collision_flags_unchanged=True,scorer_byte_identical=True,
    finger_adapter_sha256=sha(a.output/'finger_adapter.json'),physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='dependencies'}),flush=True)
