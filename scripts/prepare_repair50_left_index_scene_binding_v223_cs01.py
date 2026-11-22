"""Bind an independently inferred left-index layer to an unchanged ball scene.

Source body23, all wrist references, right fingers and initial key stay exact.
This is opt-in morphology completion, not task or physical acceptance.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--fingers',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source,motion,digest=source_for(606);old,old_record=load_adapter(a.base/'finger_adapter.json',source,digest,606);new,new_record=load_adapter(a.fingers,source,digest,606);base_report=json.loads((a.base/'report.json').read_text());assert base_report['number']==606 and base_report['wrist_adapter_sha256']==sha(a.wrists)
allowed={'left_hand_index_0_joint','left_hand_index_1_joint'};changed=[n for n in old[0] if any(x[n]!=y[n] for x,y in zip(old,new))];assert set(changed)<=allowed;assert old[0]==new[0]
rate=max(abs(new[k+1][n]-new[k][n])/(source['target_times_seconds'][k+1]-source['target_times_seconds'][k]) for k in range(len(new)-1) for n in new[k]);assert rate<=6+1e-8
files=[motion,a.base/'report.json',a.base/'finger_adapter.json',a.fingers,a.wrists,Path(__file__)]+[p for p in (a.base/'scene').rglob('*') if p.is_file()];dependencies={str(p):sha(p) for p in files}
a.output.mkdir(parents=True,exist_ok=False);shutil.copytree(a.base/'scene',a.output/'scene');shutil.copyfile(a.fingers,a.output/'finger_adapter.json');(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
for p in (a.base/'scene').rglob('*'):
 if p.is_file():assert sha(p)==sha(a.output/'scene'/p.relative_to(a.base/'scene'))
assert all(sha(Path(p))==h for p,h in dependencies.items())
report=dict(number=606,status='BOUND_UNCHANGED_SCENE_REQUIRES_INDEPENDENT_GEOMETRY_AND_PHYSICS',dependencies=dependencies,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,source_body23_and_all_wrists_preserved=True,right_finger_references_preserved=True,initial_key_preserved=True,changed_inferred_channels=changed,maximum_finger_rate_rad_s=float(rate),scene_files_changed=False,physical_success='NOT_VALIDATED',source_orientation_tracking='NOT_ACCEPTED',finger_adapter_sha256=sha(a.fingers),wrist_adapter_sha256=sha(a.wrists))
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
