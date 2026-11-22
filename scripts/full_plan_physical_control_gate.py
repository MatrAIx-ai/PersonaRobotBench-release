"""Supplemental geometry gate builder; never replaces semantic/visual review."""
import argparse,json,hashlib
from pathlib import Path
from signing_hand_body_guard_v1 import audit
from signing_guard_evidence_v1 import validate_class
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--semantic-gate',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();gate=a.semantic_gate.resolve();g=json.loads(gate.read_text());cases=json.loads(a.cases.read_text());assert g['status']=='VALIDATED_SCOPED_CONTROLS';assert set(cases)=={c['name'] for c in g['cases']};assert not a.out.exists();a.out.parent.mkdir(parents=True,exist_ok=True)
 rows=[];bindings={str(gate):sha(gate),str(a.cases.resolve()):sha(a.cases)}
 for c in g['cases']:
  entry=cases[c['name']];run=Path(entry['run'] if isinstance(entry,dict) else entry).resolve();semantic=Path(entry.get('semantic_result',run/'semantic_result/result.json') if isinstance(entry,dict) else run/'semantic_result/result.json').resolve();assert semantic.is_file();out=run/'supplemental_body_guard_v1'
  if not (out/'result.json').exists():r=audit(run,out)
  else:r=json.loads((out/'result.json').read_text());assert r['trace_sha256']==sha(run/'trace.json') and r['verification_sha256']==sha(run/'verification.json')
  for path in [run/'trace.json',run/'verification.json',out/'result.json',out/'timeseries.json',semantic]:bindings[str(path)]=sha(path)
  rows.append(dict(name=c['name'],semantic_expected=c.get('status',c.get('result')),nonpenetration=r['passed'],body_guard=str(out/'result.json'),semantic_result=str(semantic),role=entry.get('role','semantic_control') if isinstance(entry,dict) else 'semantic_control',original_semantic_result_sha256=c.get('result_sha256'),supplemental_semantic_result_sha256=sha(semantic),supplemental_replacement=bool(c.get('result_sha256') and c['result_sha256']!=sha(semantic))))
 positive=[r for r in rows if r['semantic_expected'] in ['PASS','PASS*']];ok=positive and all(r['nonpenetration'] for r in positive)
 result=dict(status='VALIDATED_SUPPLEMENTAL_PHYSICAL_CONTROLS' if ok else 'PHYSICAL_CONTROL_REPAIR_REQUIRED',scope='Supplemental measured geometry audit, original independent semantic/control/visual gates remain mandatory. All semantic positive controls must be physically clear. Negative cases retain their separately established semantic rejection.',semantic_control_gate=str(gate),semantic_control_gate_sha256=sha(gate),cases=rows,bindings=bindings)
 candidate=a.out.with_name(a.out.name+'.candidate');assert not candidate.exists();candidate.write_text(json.dumps(result,indent=2))
 if ok:
  try:validate_class(candidate,gate)
  except Exception as e:
   result.update(status='REJECTED_SUPPLEMENTAL_EVIDENCE',rejection=repr(e));candidate.write_text(json.dumps(result,indent=2));candidate.rename(a.out.with_name(a.out.name+'.rejected'));raise
 candidate.rename(a.out)
 print(json.dumps(dict(status=result['status'],cases=len(rows),positive=len(positive))))
if __name__=='__main__':main()
