"""Hash and numerical QA of archived inputs; no motion edits or success claims."""
import argparse,hashlib,json,socket
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--comparison',type=Path,required=True);p.add_argument('--collision-audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
ROOT=Path('/home/myid/zl00705/RoboBench_interaction_20261010');RUN=Path('/dev/shm/robobench_source_remaining18_20261017')
expected={r['number']:(r['key'],r['motion_sha256']) for r in json.loads((ROOT/'reports/task_models62/source_replay_verification.json').read_text())['samples']}
for r in json.loads(a.comparison.read_text())['cases']:
    if r['status']=='COMPARED':expected[r['number']]=(r['sample'],r['source_sha256'])
scope=sorted({n for r in json.loads(a.collision_audit.read_text())['variants'] for n in r['numbers']})
rows=[]
for n in scope:
    case_path=RUN/f'baseline_scenes/{n}/case.json';candidates=[]
    if case_path.exists():
        case=json.loads(case_path.read_text());candidates.append(Path(case['motion_path']))
        if n not in expected:expected[n]=(case.get('sample',str(n)),case['motion_sha256'])
    key,digest=expected[n];sample=key.split('/')[-1]
    for base in [ROOT/'outputs/recheck700_20261015/input/motion_player/bundles',ROOT/'motion_player/bundles',
                 ROOT/'outputs/recheck700_20261015/input/work/persona-branch-review-20261005/examples/real_human']:
        candidates.extend(base.glob(f'*/samples/{sample}/*.npz'))
    verified=next((v for v in candidates if v.exists() and hashlib.sha256(v.read_bytes()).hexdigest()==digest),None)
    row={'number':n,'expected_sha256':digest,'scope':'Archived input identity only, not executed-action similarity or task success'}
    if verified is None:
        row['status']='SOURCE_UNAVAILABLE_OR_HASH_MISMATCH';rows.append(row);continue
    with np.load(verified,allow_pickle=False) as z:
        times=z['target_times_seconds'];assert np.isfinite(times).all() and np.all(np.diff(times)>0)
        assert all(np.isfinite(z[k]).all() for k in z.files if np.issubdtype(z[k].dtype,np.number))
        row.update(status='PASS',input_preservation_percent=100.,frames=len(times),duration_s=float(times[-1]-times[0]),
                   timestamps_sha256=hashlib.sha256(times.tobytes()).hexdigest())
    assert hashlib.sha256(verified.read_bytes()).hexdigest()==digest
    rows.append(row)
out={'host':socket.gethostname(),'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL','samples':rows,
     'note':'100% means byte-identical archived input. It is not a similarity score of a successful execution.'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'status':out['status'],'total':len(rows),'passed':sum(r['status']=='PASS' for r in rows),'failed':[r['number'] for r in rows if r['status']!='PASS']}))
