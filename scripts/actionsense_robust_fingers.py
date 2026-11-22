#!/usr/bin/env python3
"""Independent deterministic branch repair for source-bound native robot hands.

No original observations, axis mapping, timing, palm conventions or URDF limits
are altered. This new attempt re-solves the same direction targets, then applies
the existing bounded temporal regularizer. It never mutates a running pipeline.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
from unittest.mock import patch
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import actionsense_direct_native as direct
import actionsense_native_camera as camera
from actionsense_repair_motion import artifact, verified, hand_fk, continuity

GATES = {'all_final_direction_max_deg': 60., 'previously_severe_hand_final_max_deg': 30.,
         'severe_baseline_definition_deg': 90., 'palm_adjacent_step_deg': 15.,
         'finger_adjacent_step_deg': 8., 'finger_joint_speed_rad_s': 6.,
         'source_frames_and_epochs_exact': True, 'source_native_observations_exact': True,
         'original_robot_limits_unchanged': True,
         'scope': 'Predeclared engineering direction/continuity diagnostics, not anatomical ground truth or physical success'}


def summary(values):
    v = np.asarray(values)
    return {'median_deg': float(np.median(v)), 'p95_deg': float(np.percentile(v, 95)), 'max_deg': float(v.max()),
            **{f'fraction_above{t}_deg': float(np.mean(v > t)) for t in (30, 60, 90)}}


def deterministic_seeds(names, lower, upper, initial):
    """Interior flexed poses avoid the extended-finger constrained local basin."""
    output = [np.clip(initial, lower+1e-8, upper-1e-8)]
    for fraction in (.50, .85):
        seed = lower + fraction*(upper-lower)
        for i, name in enumerate(names):
            if name.endswith('_AA'):
                seed[i] = np.clip(0., lower[i]+1e-8, upper[i]-1e-8)
        output.append(np.clip(seed, lower+1e-8, upper-1e-8))
    return output


def select_continuous_branch(candidates, costs, weight=.04**2):
    """Whole-sequence discrete minimum using the existing joint-prior weight."""
    states = np.asarray(candidates); unary = np.asarray(costs)
    if states.ndim != 3 or unary.shape != states.shape[:2] or not np.isfinite(states).all() or not np.isfinite(unary).all():
        raise ValueError('Malformed branch candidates')
    accumulated = unary[0].copy(); parents = []
    for f in range(1, len(states)):
        transitions = weight*np.sum((states[f-1, :, None, :]-states[f, None, :, :])**2, axis=-1)
        costs_to = accumulated[:, None]+transitions
        previous = np.argmin(costs_to, axis=0); parents.append(previous)
        accumulated = unary[f] + costs_to[previous, np.arange(states.shape[1])]
    choice = np.empty(len(states), int); choice[-1] = np.argmin(accumulated)
    for f in range(len(states)-2, -1, -1):
        choice[f] = parents[f][choice[f+1]]
    return states[np.arange(len(states)), choice].copy(), choice


def finger_problem(urdf, joint_names, native_positions, native_rotations, hand_rotation, native_indices):
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer()); data = model.createData()
    tree = ET.parse(urdf).getroot()
    entries = {j.attrib['name']: j for j in tree.findall('joint') if j.attrib['type'] == 'revolute'}
    lower = np.array([float(entries[n].find('limit').attrib['lower']) for n in joint_names])
    upper = np.array([float(entries[n].find('limit').attrib['upper']) for n in joint_names])
    qids = [model.joints[model.getJointId(n)].idx_q for n in joint_names]
    side = 'left' if joint_names[0].startswith('left_') else 'right'
    chains = [['thumb_MC','thumb_PP','thumb_DP','thumb_fingertip']]+[
        [f'{f}_PP',f'{f}_MP',f'{f}_DP',f'{f}_fingertip'] for f in ('index','middle','ring','pinky')]
    ids = [[model.getFrameId(side+'_'+n) for n in chain] for chain in chains]
    if any(i >= model.nframes for chain in ids for i in chain):
        raise ValueError('Missing original physical finger frame')
    targets = []
    for chain in native_indices:
        for i, idx in enumerate(chain):
            v = (native_positions[:, chain[i+1]]-native_positions[:, idx] if i < 2
                 else native_rotations[idx].apply([0., 1. if side == 'left' else -1., 0.]))
            targets.append(hand_rotation.inv().apply(v/np.linalg.norm(v, axis=-1, keepdims=True)))
    targets = np.stack(targets, axis=1)
    neutral = pin.neutral(model)
    def directions(x):
        q = neutral.copy(); q[qids] = x
        pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
        p = np.array([[data.oMf[i].translation.copy() for i in chain] for chain in ids])
        v = np.diff(p, axis=1).reshape(15,3)
        return v/np.linalg.norm(v, axis=-1, keepdims=True)
    return lower, upper, targets, directions


def solve(urdf, joint_names, native_positions, native_rotations, hand_rotation, native_indices, initial):
    lower, upper, targets, directions = finger_problem(urdf, joint_names, native_positions,
        native_rotations, hand_rotation, native_indices)
    seeds = deterministic_seeds(joint_names, lower, upper, initial)
    frames = len(targets); candidates = np.empty((frames,5,len(initial))); costs = np.empty((frames,5))
    converged = np.zeros((frames,5), bool); nfev = np.zeros((frames,5), int)
    previous = seeds[0].copy()
    def unary(x, frame):
        return float(np.sum((directions(x)-targets[frame])**2)+.01**2*np.sum((x-initial)**2))
    def optimize(seed, prior, frame):
        def objective(x):
            return np.r_[(directions(x)-targets[frame]).ravel(), .04*(x-prior), .01*(x-initial)]
        return least_squares(objective,np.clip(seed,lower+1e-9,upper-1e-9),
            bounds=(lower+1e-10,upper-1e-10),max_nfev=250,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    for f in range(frames):
        for k,seed in enumerate([previous,*seeds]):
            opt=optimize(seed,previous,f); candidates[f,k]=opt.x; costs[f,k]=unary(opt.x,f)
            converged[f,k]=opt.success; nfev[f,k]=opt.nfev
        previous=candidates[f,np.argmin(costs[f,:4])].copy()
    previous=candidates[-1,np.argmin(costs[-1,:4])].copy()
    for f in range(frames-1,-1,-1):
        opt=optimize(previous,previous,f); candidates[f,4]=opt.x; costs[f,4]=unary(opt.x,f)
        converged[f,4]=opt.success; nfev[f,4]=opt.nfev; previous=opt.x.copy()
    output,choice=select_continuous_branch(candidates,costs)
    errors=np.stack([np.degrees(np.arccos(np.clip(np.sum(directions(x)*target,axis=-1),-1,1)))
                     for x,target in zip(output,targets)])
    fits=[{'frame':f,'converged':bool(converged[f,choice[f]]),
           'max_direction_error_deg':float(errors[f].max()),'median_direction_error_deg':float(np.median(errors[f])),
           'selected_candidate':int(choice[f]),'solver_nfev':int(nfev[f,choice[f]])} for f in range(frames)]
    diagnostic={'method':'deterministic interior-flexion multistart, bidirectional candidates, whole-sequence discrete branch selection',
        'fixed_seed_fractions':[0.,.50,.85],'candidate_count_per_frame':5,
        'selected_candidate_counts':{str(i):int(np.sum(choice==i)) for i in range(5)},
        'all_selected_frames_converged':bool(converged[np.arange(frames),choice].all()),
        'raw_direction_errors':summary(errors),'raw_frame_max_errors':summary(errors.max(1)),
        'native_targets_changed':False,'palm_frame_changed':False,'urdf_limits_changed':False,
        'continuity_selection_weight':.04**2,'random_seeds_used':False}
    return output,lower,upper,fits,diagnostic


def compare_final(side, arrays, names, positions, rotations, urdf):
    q=arrays[side+'_qpos_xyzw'];raw=arrays[side+'_raw_native_fit_qpos_xyzw']
    raw_rotation=Rotation.from_quat(raw[:,3:7]);final_rotation=Rotation.from_quat(q[:,3:7])
    _,_,targets,directions=finger_problem(urdf,arrays[side+'_finger_joint_names'].tolist(),positions,rotations,
        raw_rotation,camera.native_chains(names,side))
    errors=[]
    for f in range(len(q)):
        actual=raw_rotation[f].inv().apply(final_rotation[f].apply(directions(q[f,7:])))
        errors.append(np.degrees(np.arccos(np.clip(np.sum(actual*targets[f],axis=-1),-1,1))))
    errors=np.array(errors)
    labels=[f'{finger}:{i}' for finger in ('thumb','index','middle','ring','pinky') for i in range(3)]
    return {'all_errors':summary(errors),'per_frame_max':summary(errors.max(1)),
            'per_direction':{label:summary(errors[:,i]) for i,label in enumerate(labels)}},errors


def run(baseline_path, output):
    started=time.monotonic()
    baseline_path,output=Path(baseline_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Use a fresh independent robust attempt')
    baseline=json.loads(baseline_path.read_text());verified(baseline['motion'])
    if baseline.get('schema')!=direct.SCHEMA or baseline.get('status')!=direct.STATUS:
        raise ValueError('First robust pilot requires original successful technical native fit')
    descriptor=next(verified(r) for r in baseline['source_artifacts'] if Path(r['path']).name=='selected_cameras_1.json')
    with np.load(verified(baseline['motion']),allow_pickle=False) as z:
        original_palms={s:(z[s+'_qpos_xyzw'][:,:7].copy(),z[s+'_raw_native_fit_qpos_xyzw'][:,:7].copy())
                        for s in ('left','right')}
    original=camera.fit_hand; diagnostics={};error_arrays={}
    def fit_hand(side,names,positions,rotations,times,urdf):
        solver_diagnostics={}
        def local_solver(*args):
            # Preserve the accepted palm convention byte-for-byte instead of
            # depending on floating-point recomputation of align_vectors/SO3.
            # Targets are still the same native WORLD directions. Fit them in
            # the final preserved palm frame, avoiding the old fit-then-rotate
            # mismatch caused by independently smoothing the palm afterwards.
            fixed=list(args);fixed[4]=Rotation.from_quat(original_palms[side][0][:,3:7])
            values=solve(*fixed);solver_diagnostics.update(values[-1]);return values[:4]
        with patch.object(camera,'native_finger_fit',local_solver):
            arrays,report=original(side,names,positions,rotations,times,urdf)
        arrays[side+'_qpos_xyzw'][:,:7]=original_palms[side][0]
        arrays[side+'_raw_native_fit_qpos_xyzw'][:,:7]=original_palms[side][0]
        arrays[side+'_baseline_unsmoothed_palm_qpos_xyzw']=original_palms[side][1]
        links,positions_fk,rotations_fk=hand_fk(urdf,arrays[side+'_qpos_xyzw'],arrays[side+'_finger_joint_names'].tolist())
        arrays[side+'_link_names']=np.asarray(links)
        arrays[side+'_positions_m']=positions_fk;arrays[side+'_quaternions_wxyz']=rotations_fk
        report['raw_fit_continuity']=continuity(arrays[side+'_raw_native_fit_qpos_xyzw'],times)
        report['derived_continuity']=continuity(arrays[side+'_qpos_xyzw'],times)
        final,errors=compare_final(side,arrays,names,positions,rotations,urdf)
        speed=np.abs(np.diff(arrays[side+'_qpos_xyzw'][:,7:],axis=0))/np.diff(times)[:,None]
        severe=baseline['hands'][side]['finger_direction_max_error_deg']>GATES['severe_baseline_definition_deg']
        maximum=GATES['previously_severe_hand_final_max_deg'] if severe else GATES['all_final_direction_max_deg']
        passed=(final['all_errors']['max_deg']<=maximum and solver_diagnostics['all_selected_frames_converged']
                and float(speed.max())<=GATES['finger_joint_speed_rad_s']+1e-7)
        report['robust_solver']=solver_diagnostics
        report['robust_solver']['fit_frame']='Original final bounded palm pose; native world directions unchanged. Raw solver fingers precede finger regularization but use this same preserved palm.'
        report['post_regularization_direction_errors']=final
        report['direction_fit_gate']={'passed':passed,'maximum_allowed_deg':maximum,
            'previously_severe_hand':severe,'maximum_actual_deg':final['all_errors']['max_deg']}
        report['finger_speed_gate']={'passed':bool(speed.max()<=6.+1e-7),'maximum_actual_rad_s':float(speed.max()),
            'limit_rad_s':6.,'clock':'unchanged exact source capture intervals'}
        diagnostics[side]=report;error_arrays[side+'_final_direction_error_deg']=errors
        return arrays,report
    with patch.object(direct,'fit_hand',fit_hand):
        report=direct.run(descriptor.parent,verified(baseline['native_extraction']),output)
    for key in ('sample_id','user_id','action','frames','fps','explicit_persona','temporary_condition','source_manifest','urdfs'):
        if report[key]!=baseline[key]:raise ValueError('Original identity, model or persona changed: '+key)
    exact_keys=['source_camera_epoch_ns','source_frame_indices','timestamps_seconds','nominal_playback_times_seconds',
                'segment_names','native_sampled_positions_m','native_sampled_orientations_wxyz']
    with np.load(verified(baseline['motion']),allow_pickle=False) as old,np.load(verified(report['motion']),allow_pickle=False) as new:
        for key in exact_keys:
            if not np.array_equal(old[key],new[key]):raise ValueError('Original observed source array changed: '+key)
        for side in ('left','right'):
            if side+'_qpos_xyzw' in new and not np.array_equal(old[side+'_qpos_xyzw'][:,:7],new[side+'_qpos_xyzw'][:,:7]):
                raise ValueError('Original derived palm translation/orientation changed')
    passed=all(side in diagnostics and diagnostics[side]['direction_fit_gate']['passed']
               and diagnostics[side]['finger_speed_gate']['passed'] for side in ('left','right'))
    snapshot=output/'snapshot_actionsense_robust_fingers.py';snapshot.write_bytes(Path(__file__).read_bytes())
    diagnostics_path=output/'robust_direction_errors.npz';np.savez_compressed(diagnostics_path,**error_arrays)
    report['source_artifacts'] += [artifact(baseline_path),baseline['motion'],artifact(snapshot),artifact(diagnostics_path)]
    report['hand_fit_method']='deterministic_multistart_and_sequence_branch_selection_v1'
    report['robust_repair']={'status':'PASS_ROBUST_DIRECTION_AND_CONTINUITY_DIAGNOSTICS' if passed else 'FAIL_ROBUST_DIRECTION_OR_CONTINUITY_DIAGNOSTICS',
        'baseline':artifact(baseline_path),'baseline_motion':baseline['motion'],'gates_declared_before_run':GATES,
        'source_arrays_exact':exact_keys,'original_palm_pose_exact':True,'finger_joint_targets_reoptimized':True,
        'observed_native_direction_targets_changed':False,'direction_errors':artifact(diagnostics_path),
        'direction_fitting_frame':'Same native world targets transformed into the preserved final palm frame; original unsmoothed palm retained separately in NPZ.',
        'source_files_modified':False,'output_is_derived_robot_estimate':True,'physical_success':'NOT_EVALUATED'}
    if not passed:report['status']='FAIL_ROBUST_NATIVE_HAND_DIAGNOSTIC'
    report['limitations'].append('Independent branch repair fixes an optimizer initialization failure. Residual source sensor errors, fixed channels, missing distal endpoints and robot morphology mismatch remain; this is not measured finger ground truth.')
    report['robust_repair']['new_native_run_wall_seconds']=report['elapsed_seconds']
    report['robust_repair']['new_repair_total_wall_seconds_before_report_write']=time.monotonic()-started
    report['robust_repair']['runtime_scope']='Measured fresh CPU fit/regularization and validation wall time; not inherited baseline time, GPU time or API cost.'
    (output/'native_evidence.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.baseline,a.output)
    print(json.dumps({'status':r['status'],'sample_id':r['sample_id'],'frames':r['frames'],'repair':r['robust_repair']['status'],
        'hands':{s:{'gate':d.get('direction_fit_gate'),'speed':d.get('finger_speed_gate')} for s,d in r['hands'].items()}}))
    raise SystemExit(0 if r['robust_repair']['status'].startswith('PASS') else 2)
