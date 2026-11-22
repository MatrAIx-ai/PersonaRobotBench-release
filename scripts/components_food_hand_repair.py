"""Independent 113 source-hand refit; unchanged observations and quality gates.

The old least-squares solution sacrificed isolated phalanx directions. A fourth-
power directional objective reduces these outliers, followed by the existing
bounded temporal regularizer with reduced acceleration/jerk penalties (10,10/3).
The hard direction, step, velocity and joint-limit gates remain unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from actionsense_robust_fingers import finger_problem, compare_final, GATES
from actionsense_native_camera import native_chains
from actionsense_repair_motion import smooth_bounded, hand_fk, continuity


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    evidence=json.loads((a.source/'native_evidence.json').read_text())
    with np.load(a.source/'native_world_hands.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    exact={k:v.copy() for k,v in arrays.items() if not k.startswith('left_')}
    original_palm=arrays['left_qpos_xyzw'][:,:7].copy()
    names=arrays['segment_names'].tolist();positions=arrays['native_sampled_positions_m']
    rotations=[Rotation.from_quat(arrays['native_sampled_orientations_wxyz'][:,i],scalar_first=True) for i in range(63)]
    urdf=Path(evidence['urdfs']['left']['path']);q=arrays['left_qpos_xyzw'];joint_names=arrays['left_finger_joint_names'].tolist()
    assert hashlib.sha256(urdf.read_bytes()).hexdigest()==evidence['urdfs']['left']['sha256']
    lower,upper,targets,directions=finger_problem(urdf,joint_names,positions,rotations,Rotation.from_quat(q[:,3:7]),native_chains(names,'left'))
    optimized=[];converged=[]
    for i,(row,target) in enumerate(zip(q,targets)):
        def objective(x):
            err=directions(x)-target
            # Squared norm of this residual equals the sum of fourth powers of
            # direction chord error. No targets, limits, or time points change.
            return np.r_[(err*np.linalg.norm(err,axis=1)[:,None]).ravel(),.002*(x-row[7:])]
        fit=least_squares(objective,row[7:],bounds=(lower+1e-8,upper-1e-8),max_nfev=250,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        optimized.append(fit.x);converged.append(bool(fit.success))
    fingers,reg=smooth_bounded(np.array(optimized),lower+1e-6,upper-1e-6,np.deg2rad(8.-1e-5),acceleration_weight=10.,jerk_weight=10./3)
    arrays['left_qpos_xyzw'][:,7:]=fingers
    arrays['left_raw_native_fit_qpos_xyzw'][:,7:]=np.array(optimized)
    arrays['left_native_direction_fit_joints_rad']=np.array(optimized)
    links,points,rot=hand_fk(urdf,arrays['left_qpos_xyzw'],joint_names)
    arrays['left_link_names']=np.array(links);arrays['left_positions_m']=points;arrays['left_quaternions_wxyz']=rot
    diagnostics,errors=compare_final('left',arrays,names,positions,rotations,urdf)
    times=arrays['timestamps_seconds'];delta=np.diff(fingers,axis=0)
    speed=float(np.max(np.abs(delta)/np.diff(times)[:,None]));step=float(np.degrees(np.abs(delta)).max())
    gates=dict(direction_max_deg=float(errors.max()),direction_limit_deg=60.,speed_max_rad_s=speed,speed_limit_rad_s=6.,adjacent_step_max_deg=step,adjacent_step_limit_deg=8.,all_optimizers_converged=all(converged))
    passed=errors.max()<=60 and speed<=6 and step<=8 and all(converged)
    assert all(np.array_equal(arrays[k],v) for k,v in exact.items())
    assert np.array_equal(arrays['left_qpos_xyzw'][:,:7],original_palm)
    np.savez_compressed(a.out/'native_world_hands.npz',**arrays)
    np.savez_compressed(a.out/'direction_errors.npz',left_final_direction_error_deg=errors)
    report=dict(status='PASS_SOURCE_HAND_DIAGNOSTICS' if passed else 'FAIL_SOURCE_HAND_DIAGNOSTICS',sample_id='S00_split2_label020',source_clip_id=113,
                baseline_evidence=str(a.source/'native_evidence.json'),baseline_sha256=hashlib.sha256((a.source/'native_world_hands.npz').read_bytes()).hexdigest(),
                baseline_max_deg=evidence['hands']['left']['direction_fit_gate']['maximum_actual_deg'],
                source_observations_times_right_hand_exact=True,palm_poses_exact=True,urdf_limits_unchanged=True,original_gates=GATES,
                gates=gates,derived_continuity=continuity(arrays['left_qpos_xyzw'],times),regularizer=reg,direction_diagnostics=diagnostics,
                method='Fourth-power direction chord objective; existing bounded temporal regularizer with acceleration=10, jerk=10/3 (previously30/10); unchanged hard gates. New independent robot estimate.',
                source_files_modified=False,task_success='NOT_EVALUATED',physical_success='NOT_EVALUATED',elapsed_seconds=time.monotonic()-start)
    (a.out/'repair_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['status','baseline_max_deg','gates','elapsed_seconds']}))
    return 0 if passed else 2


if __name__=='__main__':raise SystemExit(main())
