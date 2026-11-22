"""Independent arm finite differences and heldout prediction errors."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from signing_arm_kinematics_v6 import differential,JOINTS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--controls',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[];bindings={}
 for config in ['neutral','bent']:
  run=a.controls/f'{config}_attempt01';v=json.loads((run/'verification.json').read_text());t=json.loads((run/'trace.json').read_text());assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0
  base=[f for f in t if f['phase']=='base_hold'][-1];before=differential(base,v)
  phases=[f'{j}_{sign}_hold' for j in JOINTS for sign in [-1,1]]+['heldout_hold']
  for phase in phases:
   frame=[f for f in t if f['phase']==phase][-1];after=differential(frame,v)
   for side in ['left','right']:
    x=before[side];y=after[side];dq=np.array(y['current_joint_rad'])-x['current_joint_rad'];prediction=np.array(x['measured_feature'])+np.array(x['jacobian_per_radian'])@dq;error=float(np.max(np.abs(prediction-y['measured_feature'])));assert abs(dq).sum()<=.121
    rows.append(dict(configuration=config,side=side,phase=phase,heldout=phase=='heldout_hold',delta_actual_rad=dq.tolist(),max_feature_error=error))
  for f in ['trace.json','verification.json']:bindings[str(run/f)]=sha(run/f)
 maximum=max(r['max_feature_error'] for r in rows);heldout=max(r['max_feature_error'] for r in rows if r['heldout']);result=dict(status='PASS' if maximum<=.03 else 'FAIL',module_sha256=sha(Path(__file__).with_name('signing_arm_kinematics_v6.py')),max_error=maximum,heldout_max_error=heldout,threshold=.03,rows=rows,bindings=bindings,scope='Generic local physical arm differential; no task or persona success')
 a.out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['rows','bindings']}))
if __name__=='__main__':main()
