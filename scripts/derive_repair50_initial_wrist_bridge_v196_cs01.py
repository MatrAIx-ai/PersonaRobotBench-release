"""Opt-in inferred initial wrist bridge; no body23/source/timestamp changes.

Connect a bounded initial geometric preshape to existing inferred wrists at
the earliest native key admitting the unchanged6rad/s cap. This is explicit
inference, not observed wrist motion or a task-success reference.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from pxr import Usd,UsdPhysics
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter,reference_similarity
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[606,607],required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--initial-search',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number);base,parent=load_adapter(a.baseline,source,digest,a.number);search=json.loads(a.initial_search.read_text())
assert search['number']==a.number and search['source_motion_sha256']==digest
seed=next(x for x in search['samples'] if x['status']=='INITIAL_LIMITED_CLEARANCE_CANDIDATE')
names=[n for n in base[0] if n.startswith('right_')];assert set(names)==set(seed['right_wrist_positions_rad'])
start=np.array([seed['right_wrist_positions_rad'][n] for n in names]);times=source['target_times_seconds']
end=next(k for k in range(1,len(times)) if np.all(abs(np.array([base[k][n] for n in names])-start)<=6*(times[k]-times[0])+1e-10))
values={n:[x[n] for x in base] for n in base[0]}
for k in range(end+1):
    u=(times[k]-times[0])/(times[end]-times[0]);q=(1-u)*start+u*np.array([base[end][n] for n in names])
    for n,v in zip(names,q):values[n][k]=float(v)
record={k:parent[k] for k in ('schema','number','observed','source_motion_sha256','original_timestamp_sha256','times_seconds')}
record.update(wrist_positions_rad=values,provenance='Explicit object-geometry-conditioned initial wrist inference returning to prior native reference under6rad/s; no original source edit or default playback replacement',
    inference_scope=dict(initial_static_search_sha256=sha(a.initial_search),parent_wrist_sha256=sha(a.baseline),last_bridge_key=end,last_bridge_time_s=float(times[end]),body23_and_times_changed=False,all_left_wrists_unchanged=True,task_scores_used=False),
    source_orientation_tracking='RECOMPUTATION_REQUIRED_NOT_ACCEPTED',physical_success='NOT_VALIDATED')
catalog=json.loads((root/'motion_player/task_models/index.json').read_text());row=next(x for x in catalog['samples'] if x['number']==a.number);stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
joints={p.GetName():UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
for n,v in values.items():
    lo,hi=np.deg2rad([joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()]);assert np.all(np.asarray(v)>=lo-1e-8) and np.all(np.asarray(v)<=hi+1e-8)
rate=max(float(np.max(abs(np.diff(v))/np.diff(times))) for v in values.values());assert rate<=6+1e-8
deps={str(f):sha(f) for f in (motion,a.baseline,a.initial_search,Path(__file__))}
a.output.mkdir(parents=True,exist_ok=False);path=a.output/'wrist_adapter.json';path.write_text(json.dumps(record,indent=2));refs,_=load_adapter(path,source,digest,a.number)
assert all(refs[k][n]==base[k][n] for k in range(len(base)) for n in base[0] if n.startswith('left_'))
assert all(refs[k]==base[k] for k in range(end,len(base)))
assert all(sha(Path(f))==h for f,h in deps.items())
(a.output/'deriver_snapshot.py').write_bytes(Path(__file__).read_bytes())
out=dict(number=a.number,status='INFERRED_INITIAL_WRIST_BRIDGE_REQUIRES_FULL_AUDITS',dependencies=deps,source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,
    source_body23_preserved=True,left_wrist_references_preserved=True,source_reference_similarity=reference_similarity(source,refs),
    last_bridge_key=end,last_bridge_time_s=float(times[end]),maximum_native_wrist_rate_rad_s=rate,mechanical_bounds_pass=True,
    right_references_after_bridge_preserved=True,default_source_replay_replaced=False,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='dependencies'}),flush=True)
