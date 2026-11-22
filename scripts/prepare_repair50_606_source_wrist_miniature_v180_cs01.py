"""Explicit source606-only wrist completion and separate miniature initial scene.

Right source-orientation adapter and existing left adapter are bound to606.
Source29 archive remains untouched; body23, clocks and inferred fingers freeze.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import numpy as np
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter
p=argparse.ArgumentParser();p.add_argument('--left-parent',type=Path,required=True);p.add_argument('--right-parent',type=Path,required=True);p.add_argument('--grasp',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(606);left,l=load_adapter(a.left_parent,source,digest,606);right,r=load_adapter(a.right_parent,source,digest,606)
assert 'temporal_source_orientation_audit' in r
deps={str(f):sha(f) for f in (motion,a.left_parent,a.right_parent,a.grasp/'finger_adapter.json',a.grasp/'report.json')}
out={k:l[k] for k in ('schema','number','observed','source_motion_sha256','original_timestamp_sha256','times_seconds')}
out['wrist_positions_rad']={n:[x[n] for x in (right if n.startswith('right_') else left)] for n in left[0]}
out.update(parent_left_sha256=sha(a.left_parent),parent_right_sha256=sha(a.right_parent),
    source_body23_or_clock_modified=False,provenance='606 source-only right thumb-anchor wrist with clean left wrist; explicit morphology inference; object-free orientation parent',
    parent_right_source_orientation_audit=r['temporal_source_orientation_audit']['right'],physical_success='NOT_VALIDATED')
a.output.mkdir(parents=True,exist_ok=False);path=a.output/'wrist_adapter.json';path.write_text(json.dumps(out,indent=2))
refs,_=load_adapter(path,source,digest,606)
assert all(x[n]==left[i][n] for i,x in enumerate(refs) for n in x if n.startswith('left_'))
assert max(abs(refs[i+1][n]-refs[i][n])/(source['target_times_seconds'][i+1]-source['target_times_seconds'][i]) for i in range(len(refs)-1) for n in refs[i])<=6+1e-7
cmd=[sys.executable,str(root/'scripts/prepare_repair50_g1_ball_variant_v179_cs01.py'),'--number','606','--baseline-fingers',str(a.grasp/'finger_adapter.json'),'--wrists',str(path),'--miniature-grasp',str(a.grasp),'--output',str(a.output/'miniature')]
completed=subprocess.run(cmd)
assert all(sha(Path(f))==h for f,h in deps.items())
report=dict(number=606,status='INITIAL_GEOMETRY_CANDIDATE_NOT_PHYSICS' if completed.returncode==0 else 'REJECTED_INITIAL_OBJECT_GEOMETRY',dependencies=deps,
    source_motion_sha256=digest,source_arrays_or_timestamps_modified=False,source_body23_and_left_wrist_preserved=True,inferred_fingers_unchanged=True,
    wrist_adapter_sha256=sha(path),worker_returncode=completed.returncode,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
raise SystemExit(completed.returncode)
