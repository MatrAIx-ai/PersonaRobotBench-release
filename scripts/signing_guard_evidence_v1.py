"""Verify supplemental measured collider evidence without changing semantic scores."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(path,physical):
 path,physical=Path(path),Path(physical);r=json.loads(path.read_text());v=json.loads((physical/'verification.json').read_text())
 validation=ROOT/'outputs/claims/full_plan_20261022/hand_body_guard_v1/validation.json';cal=json.loads(validation.read_text())
 assert cal['status']=='VALIDATED_CLASS_INDEPENDENT_CONVEX_NONPENETRATION_GUARD' and not cal['pending']
 for p,h in cal['bindings'].items():assert sha(ROOT/p)==h,p
 assert r['passed'] is True and r['status']=='PASS_MEASURED_NONPENETRATION' and r['clip']==v['clip']
 assert r['detector_sha256']==cal['detector_sha256']==sha(ROOT/'scripts/signing_hand_body_guard_v1.py')
 assert r['trace_sha256']==sha(physical/'trace.json') and r['verification_sha256']==sha(physical/'verification.json')
 for p,h in r['source_hashes'].items():assert sha(ROOT/p)==h,p
 hand_map=json.loads((ROOT/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json').read_text())
 assert all(m['collision_approximation']=='convexHull' for m in hand_map['meshes'])
 for asset_name,digest in hand_map['asset_hashes'].items():assert sha(ROOT/asset_name)==digest,asset_name
 series=path.parent/'timeseries.json';assert sha(series)==r['timeseries_sha256']
 frames=json.loads(series.read_text());trace=json.loads((physical/'trace.json').read_text())
 assert len(frames)==r['frames']==len(trace) and not r['failed_frames']
 assert all(f['nonpenetration'] is True and not f['overlap_pairs'] and f['t']==t['t'] for f,t in zip(frames,trace))
 return r

def validate_class(path,semantic_gate):
 path,semantic_gate=Path(path),Path(semantic_gate);p=json.loads(path.read_text());g=json.loads(semantic_gate.read_text())
 assert p['status']=='VALIDATED_SUPPLEMENTAL_PHYSICAL_CONTROLS'
 assert Path(p['semantic_control_gate']).resolve()==semantic_gate.resolve() and p['semantic_control_gate_sha256']==sha(semantic_gate)
 for name,digest in p['bindings'].items():assert sha(name)==digest,name
 expected={r['name']:r.get('status',r.get('result')) for r in g['cases']}
 assert {r['name']:r['semantic_expected'] for r in p['cases']}==expected
 positive=[r for r in p['cases'] if r['semantic_expected'] in ['PASS','PASS*']]
 assert positive and any(r['semantic_expected']=='FAIL' for r in p['cases'])
 for r in p['cases']:
  audit_path=Path(r['body_guard']);result=json.loads(audit_path.read_text())
  matches=[Path(name).parent for name,digest in p['bindings'].items() if Path(name).name=='trace.json' and digest==result['trace_sha256']]
  assert len(matches)==1
  semantic_path=Path(r['semantic_result']);assert str(semantic_path) in p['bindings'] and sha(semantic_path)==p['bindings'][str(semantic_path)]
  semantic=json.loads(semantic_path.read_text());actual=semantic.get('authored_task_success',semantic.get('scoped_lexical_task_success',semantic.get('task_success')))
  assert semantic['checker_sha256']==g['checker_sha256'] and semantic['trace_sha256']==result['trace_sha256'] and semantic['verification_sha256']==result['verification_sha256']
  terms=semantic.get('terms',semantic.get('checks',{}));assert terms
  if r['semantic_expected'] in ['PASS','PASS*']:
   assert actual in ['PASS','PASS*'] and all(v is True for v in terms.values()) and r['nonpenetration'] is True
   validate(audit_path,matches[0])
  else:
   assert actual=='FAIL'
   manual_failures=[k for k,v in terms.items() if v is False and k not in ['hand_head_torso_and_interhand_nonpenetration']]
   assert manual_failures or (r.get('role')=='physical_negative' and not result['passed']), 'A semantic confusion cannot be validated only by a physical collision failure'
 return p
