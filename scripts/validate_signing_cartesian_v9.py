"""Recompute generic IK and readback from preserved actual calibration states."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from signing_cartesian_v9 import solve,readback
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(base):
    rows=[];bindings={};driver=sha(ROOT/'scripts/components_signing_generic_v9.py')
    for name in ['small','medium','orientation','heldout_bent']:
        p=base/'controls01'/(name+'_attempt01');v=json.loads((p/'verification.json').read_text());trace=json.loads((p/'trace.json').read_text());events=json.loads((p/'autonomous_events.json').read_text())
        assert v['status']=='EXECUTED' and v['pose_updates_after_reset']==0 and v['implementation_sha256']==driver
        for e in events:
            assert e['result']['status']=='success'
            if e['action']['skill']!='move_hand_pose':continue
            r=e['result']['cartesian_resolution'];before=r['pre_action_measured_state'];after=r['post_action_measured_state']
            for snapshot in [before,after]:
                raw=next(f for f in trace if abs(f['t']-snapshot['t'])<1e-7)
                for key in ['joint_positions_rad','link_positions_m','link_quaternions_wxyz']:assert np.array_equal(raw[key],snapshot[key]),'IK snapshot differs from independently saved trace'
            repeated=solve(before,v,e['action']['hand_goals'])
            assert [x['joint'] for x in repeated['joint_targets']]==[x['joint'] for x in r['solution']['joint_targets']]
            qa=np.array([x['position_rad'] for x in repeated['joint_targets']]);qb=np.array([x['position_rad'] for x in r['solution']['joint_targets']]);rounding=128*np.finfo(float).eps*max(1,float(abs(qb).max()))
            assert np.max(abs(qa-qb))<=rounding,'Resolved motor endpoint changed beyond floating-point rounding'
            actual=readback(after,v,e['action']['hand_goals']);assert all(x['passed'] for x in actual.values())
            for side,x in actual.items():
                assert r['readback'][side]['passed']==x['passed']
                for key in ['position_error_widths','axis_error']:assert abs(x[key]-r['readback'][side][key])<=128*np.finfo(float).eps
            rows.append(dict(control=name,readback=actual))
        for name2 in ['verification.json','trace.json','autonomous_events.json','replay.mp4']:bindings[str((p/name2).relative_to(ROOT))]=sha(p/name2)
    for name in ['control','no_action']:
        p=base/'controls01'/(name+'_attempt01')/'verification.json';v=json.loads(p.read_text());assert v['implementation_sha256']==driver and v['status']=='EXECUTED';bindings[str(p.relative_to(ROOT))]=sha(p)
        if name=='control':assert v['actuation_control']['measured_delta_rad']>=.1 and v['actuation_control']['max_joint_error_rad']<=.2
        else:assert v['no_action_max_drift_rad']<=.03
    return dict(status='PASS_MEASURED_GENERIC_ENDPOINT_CALIBRATION',driver_sha256=driver,solver_sha256=sha(ROOT/'scripts/signing_cartesian_v9.py'),rows=rows,bindings=bindings,scope='Scripted independent controls only, not policy or lexical success. Nonlinear rigid-frame endpoint IK physically checked in these poses. Every future action still requires measured readback; no guarantee of collision-free or Cartesian path.',pending=['Physical unreachable-goal rejection','Actual sampled image review'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=validate(a.base.resolve());a.out.write_text(json.dumps(r,indent=2));print(r['status'])
