"""Bind actual collider audits to every independent semantic control case.

Original manual scores remain unchanged. Positive manual controls must also be
physically clear; negative manual controls may reveal physical collisions too.
This does not grant any model episode success or replace actual visual review.
"""
import argparse,json,hashlib
from pathlib import Path
from signing_hand_body_guard_v1 import audit
from signing_guard_evidence_v1 import validate_class
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--semantic-gate',type=Path,required=True);p.add_argument('--controls',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 g=json.loads(a.semantic_gate.read_text());assert g['status']=='VALIDATED_SCOPED_CONTROLS';rows=[];bindings={str(a.semantic_gate.resolve()):sha(a.semantic_gate)}
 for case in g['cases']:
  raw=a.controls/(case['name']+'_attempt01');result=raw/'semantic_result/result.json';r=json.loads(result.read_text());expected=case['status'];assert sha(result)==case['result_sha256'] and r['authored_task_success']==expected
  out=raw/'actual_collider_guard'
  if not out.exists():audit(raw,out)
  guard=json.loads((out/'result.json').read_text());assert guard['trace_sha256']==sha(raw/'trace.json') and guard['verification_sha256']==sha(raw/'verification.json')
  rows.append(dict(name=case['name'],semantic_expected=expected,nonpenetration=guard['passed'],body_guard=str((out/'result.json').resolve()),semantic_result=str(result.resolve())))
  for f in [result,raw/'trace.json',raw/'verification.json',out/'result.json',out/'timeseries.json']:bindings[str(f.resolve())]=sha(f)
  if expected in ['PASS','PASS*'] and not guard['passed']:raise ValueError('positive control has actual collider penetration: '+case['name'])
 validation=ROOT/'outputs/claims/full_plan_20261022/hand_body_guard_v1/validation.json';bindings[str(validation)]=sha(validation)
 d=dict(status='VALIDATED_SUPPLEMENTAL_PHYSICAL_CONTROLS',scope=__doc__,semantic_control_gate=str(a.semantic_gate.resolve()),semantic_control_gate_sha256=sha(a.semantic_gate),cases=rows,bindings=bindings)
 tmp=a.out.with_name(a.out.name+'.pending');tmp.write_text(json.dumps(d,indent=2));validate_class(tmp,a.semantic_gate);tmp.replace(a.out);print(d['status'])
if __name__=='__main__':main()
