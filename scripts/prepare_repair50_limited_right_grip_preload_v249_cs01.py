"""Explicit reuse of existing inferred-hand preload; numeric source refs unchanged.

Actual physical finger poses must be audited separately: reference geometry
alone does not certify loaded joint targets or their resulting physical poses.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
from pxr import Usd,UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[605,606,607],required=True)
p.add_argument('--preparation',type=Path,required=True)
p.add_argument('--preload-parent',type=Path,required=True)
p.add_argument('--multiplier',type=float,default=.2)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();assert 0<a.multiplier<=1.
root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
base=a.preparation/'finger_adapter.json';refs,record=load_adapter(base,source,digest,a.number)
parent=json.loads(a.preload_parent.read_text())
assert parent.get('schema')=='inferred-dex3-native-times-v1'
# Reuse only authored controller preload for the same Dex3 joint names.
# No donor motion, native finger arrays, clock or observations are copied.
assert parent.get('finger_drive_gain_units')==record.get('finger_drive_gain_units')
assert parent.get('finger_drive_stiffness')==record.get('finger_drive_stiffness')
assert parent.get('finger_drive_damping')==record.get('finger_drive_damping')
assert record['finger_drive_preload_rad']=={}
requested_preload={n:float(v*a.multiplier) for n,v in parent['finger_drive_preload_rad'].items()}
preload=dict(requested_preload)
assert preload and all(n.startswith('right_') for n in preload)
entry=next(v for v in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if v['number']==a.number)
stage=Usd.Stage.Open(str(root/entry['scene']/'initial.usda'))
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
for n,v in preload.items():
    lo,hi=np.deg2rad([joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()])
    low_bias=min(0.,lo-min(r[n] for r in refs)+1e-7);high_bias=max(0.,hi-max(r[n] for r in refs)-1e-7)
    preload[n]=float(np.clip(v,low_bias,high_bias))
    assert all(lo-1e-9<=r[n]+preload[n]<=hi+1e-9 for r in refs)
assert any(abs(v)>1e-8 for v in preload.values()),'No mechanically admissible preload; do not change references'
deps={str(p):sha(p) for p in (motion,base,a.preload_parent,a.preparation/'report.json')}
a.output.mkdir(parents=True,exist_ok=False)
record['finger_drive_preload_rad']=preload
record['controller_profile_delta']=dict(controller_only_crossclip_transfer=True,donor_motion_or_angles_or_clock_used=False,donor_number=parent.get('number'),preload_parent_sha256=sha(a.preload_parent),multiplier=a.multiplier,requested_preload_rad=requested_preload,current_preload_rad=preload,mechanical_limits_only_clamping=True,native_numeric_arrays_modified=False,
    source_native_reference_arrays_changed=False,
    purpose='Existing inferred finger position-drive preload for physical contact retention; no prop constraints or body edits',
    full_reference_geometry_only='Does not certify loaded drive targets or actual dynamic finger geometry',
    actual_dynamic_geometry_audit_required=True)
record['provenance']='Authorized G1 miniature experiment; unchanged native inferred angles plus explicitly restored existing hand-drive preload'
(a.output/'finger_adapter.json').write_text(json.dumps(record,indent=2))
actual,_=load_adapter(a.output/'finger_adapter.json',source,digest,a.number);assert actual==refs
src=a.preparation/'scene';shutil.copytree(src,a.output/'scene')
for path in src.rglob('*'):
    if path.is_file():assert sha(path)==sha(a.output/'scene'/path.relative_to(src))
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
assert all(sha(Path(p))==h for p,h in deps.items())
report=dict(number=a.number,status='PRELOAD_VARIANT_REQUIRES_PHYSICS_AND_ACTUAL_GEOMETRY_AUDIT',dependencies=deps,
    source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,
    inferred_numeric_angle_arrays_changed=False,scene_files_changed=False,
    controller_profile_delta=record['controller_profile_delta'],drive_target_mechanical_limits_pass=True,
    finger_adapter_sha256=sha(a.output/'finger_adapter.json'),physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
