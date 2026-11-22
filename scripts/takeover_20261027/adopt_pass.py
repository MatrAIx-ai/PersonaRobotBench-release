"""Record the coordinator's actual image review of a raw-PASS* episode, then run the frozen adopter.

The adopter (scripts/full_plan_adopt_sign.py) re-validates audit, guard, class gates, hashes, frame
counts and finite states; this wrapper only adds the visual review it requires.
"""
import argparse,hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/yixuan41/prb-B12-20261019')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 for name in ['--run','--contract','--gate','--physical-gate']:p.add_argument(name,type=Path,required=True)
 p.add_argument('--id',type=int,required=True);p.add_argument('--observation',required=True);a=p.parse_args()
 run=a.run.resolve();raw=run/'job/evidence';near=run/'job/evidence_review_attempt01'
 r=json.loads((run/'semantic_result/result.json').read_text());g=json.loads((run/'actual_collider_guard/result.json').read_text())
 assert r['authored_task_success']=='PASS*' and all(r['terms'].values()) and g['passed']
 images=[x for x in [near/'review_sheet.png',run/'raw_review/sheet.png'] if x.exists()];assert len(images)==2
 (near/'visual_review.json').write_text(json.dumps(dict(viewed=True,reviewer='Claude Code coordinator actual image view (Read tool)',images={str(x):sha(x) for x in images},observations=a.observation,uncertainty='Sparse frames; every mandatory term is certified by the frozen checker on dense measured states and nonpenetration by the dense guard, not by images. No native recognition, source-motion or source-persona certification.',trace_sha256=sha(raw/'trace.json'),render_verification_sha256=sha(near/'render_verification.json'),utc=datetime.now(timezone.utc).isoformat()),indent=2))
 subprocess.run([sys.executable,str(ROOT/'scripts/full_plan_adopt_sign.py'),'--id',str(a.id),'--run',str(run),'--contract',str(a.contract.resolve()),'--gate',str(a.gate.resolve()),'--body-guard',str(run/'actual_collider_guard/result.json'),'--physical-control-gate',str(a.physical_gate.resolve())],check=True,cwd=ROOT)
 rec=json.loads((ROOT/'outputs/claims/full_plan_20261022/ledger.json').read_text())['records'][str(a.id)];print(a.id,rec['state'],rec['task_success'])
if __name__=='__main__':main()
