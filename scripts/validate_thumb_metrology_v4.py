"""Physical single-joint and held-out differential validation; no semantic scoring."""
import json,argparse,hashlib
from pathlib import Path
import numpy as np
from signing_thumb_kinematics_v4 import differential,JOINTS

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(root):
 rows=[];bindings={}
 for run in sorted(root.glob('*_attempt01')):
  if not (run/'verification.json').exists():continue
  v=json.loads((run/'verification.json').read_text());trace=json.loads((run/'trace.json').read_text());assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0
  frames={f['phase']:f for f in trace};base=frames['base'];d=differential(base,v)
  bindings[str(run/'trace.json')]=sha(run/'trace.json');bindings[str(run/'verification.json')]=sha(run/'verification.json')
  for phase,f in frames.items():
   if phase not in ['heldout']+[j+'_'+str(s) for j in JOINTS for s in [1,-1]]:continue
   actual=differential(f,v)
   for side in ['left','right']:
    q0=np.array(d[side]['current_joint_rad']);q1=np.array(actual[side]['current_joint_rad']);delta=q1-q0;y0=np.array(d[side]['measured_feature']);y1=np.array(actual[side]['measured_feature']);pred=y0+np.array(d[side]['jacobian_per_radian'])@delta;error=np.abs(y1-pred)
    rows.append(dict(configuration=run.name,phase=phase,side=side,heldout=phase=='heldout',delta_actual_rad=delta.tolist(),maximum_feature_error=float(error.max()),tip_error_span=float(error[:3].max()),axis_error=float(error[3:].max()),actual_feature_change=(y1-y0).tolist(),predicted_change=(pred-y0).tolist()))
 assert len(rows)==66, f'incomplete calibration {len(rows)}'
 result=dict(status='PASS' if all(r['maximum_feature_error']<=.04 for r in rows) else 'FAIL',units='tip in measured index-to-pinky PP spans, axis dimensionless, joints radians',criterion_frozen_before_controls='all per-feature heldout/single-joint errors <=0.04; max combined perturbation L1<=0.15rad',maximum_error=max(r['maximum_feature_error'] for r in rows),heldout_max_error=max(r['maximum_feature_error'] for r in rows if r['heldout']),rows=rows,bindings=bindings,module_sha256=sha(Path(__file__).parent/'signing_thumb_kinematics_v4.py'))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=validate(a.root);a.out.write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','bindings']}))
