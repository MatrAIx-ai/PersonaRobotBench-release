#!/usr/bin/env python3
"""Plan all 100 source identities, then explicitly repair eligible hands on CPU.

No GPU stage is launched here. Existing source/repair failures and reviewed
pilots remain immutable. Downstream commands are advisory and are emitted only
after independently checking the new hand solution against its frozen source.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from actionsense_repair_motion import artifact, verified, hand_fk, continuity
from actionsense_native_camera import native_chains
from actionsense_robust_fingers import GATES
from batch100_signing_cohort import lock, run_subprocess

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'actionsense_robust_finger_cpu_cohort_v1'
SOURCE_STATUS = 'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS'
FAILURE_STATUS = 'FAIL_ROBUST_NATIVE_HAND_DIAGNOSTIC'
FIRST = {'S00_split2_label002', 'S02_split2_label002'}
RETAINED = {'S00_split2_label010': 'attempt03', 'S00_split2_label026': 'attempt01',
            'S02_split2_label000': 'attempt02', 'S00_split2_label016': 'attempt01'}
SOURCE_FAILURES = {'SOURCE_NATIVE_NONUNIT_ORIENTATION', 'SOURCE_HAND_FIT_FAILED'}
BOUND_SCRIPTS = ['batch_actionsense_robust_fingers', 'actionsense_robust_fingers',
    'actionsense_direct_native', 'actionsense_native_camera', 'actionsense_repair_motion',
    'actionsense_exo_batch100', 'actionsense_exo_interval', 'actionsense_hand_sensor', 'rgb_source',
    'batch100_signing_cohort', 'batch100_signing', 'replay_actionsense_native_vfr',
    'replay_actionsense_direct_native_isaac6']


def read(path):
    return json.loads(Path(path).read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def fresh(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def source_clock(arrays, expected_count):
    ns, times, ids = (arrays[k] for k in ('source_camera_epoch_ns', 'timestamps_seconds', 'source_frame_indices'))
    if (ns.shape != (expected_count,) or ns.dtype.kind not in 'iu' or np.any(np.diff(ns) <= 0)
            or ids.shape != ns.shape or ids.dtype.kind not in 'iu' or np.any(np.diff(ids) != 1)
            or times.shape != ns.shape or not np.array_equal(times, (ns-ns[0])/1e9)):
        raise ValueError('Source clock must retain every integer epoch and source frame without retiming')
    error = float(np.max(abs(times-np.arange(expected_count)/22.)))
    return {'route': 'CFR' if error <= .001 else 'VFR', 'maximum_cfr_disagreement_s': error,
            'source_frames': expected_count, 'epochs_preserved': True}


def validate_baseline(path, sample, clock_row):
    source = read(path)
    if source.get('schema') != 'actionsense_direct_native_hands_v1' or source.get('status') != SOURCE_STATUS:
        raise ValueError('Require a successful original technical native fit, not a source-quality claim')
    for key in ('sample_id', 'user_id', 'action'):
        if source[key] != sample[key]:
            raise ValueError('Original source identity/action differs: '+key)
    for key, field in [('explicit_persona', 'explicit_persona'), ('temporary_condition', 'condition')]:
        if source[key] != sample.get(field, {}):
            raise ValueError('Released persona/temporary condition differs: '+key)
    for ref in source['source_artifacts']:
        verified(ref)
    for ref in source['urdfs'].values():
        verified(ref)
    manifest = read(verified(source['source_manifest']))
    if [r for r in manifest['samples'] if r['sample_id'] == source['sample_id']] != [sample]:
        raise ValueError('Unique original manifest row changed')
    with np.load(verified(source['motion']), allow_pickle=False) as data:
        clock = source_clock(data, source['frames'])
    if (clock_row['sample_id'] != source['sample_id'] or clock_row['user_id'] != source['user_id']
            or clock_row['frames'] != source['frames']
            or abs(clock_row['max_abs_capture_to_nominal_s']-clock['maximum_cfr_disagreement_s']) > 1e-12
            or clock_row['unchanged_1ms_gate_passed'] != (clock['route'] == 'CFR')):
        raise ValueError('Original source clock audit does not match this sample')
    return source, clock


def verify_repair(path, baseline_path):
    """Independent final physical-link direction/FK, clock and source checks."""
    report, baseline = read(path), read(baseline_path)
    repair = report.get('robust_repair', {})
    if (report.get('status') not in (SOURCE_STATUS, FAILURE_STATUS)
            or repair.get('baseline') != artifact(baseline_path)
            or repair.get('gates_declared_before_run') != GATES):
        raise ValueError('Unknown repair schema, source or changed predeclared gates')
    for ref in report['source_artifacts']:
        verified(ref)
    for key in ('sample_id', 'user_id', 'action', 'frames', 'fps', 'source_manifest',
                'explicit_persona', 'temporary_condition', 'urdfs'):
        if report[key] != baseline[key]:
            raise ValueError('Repair changed original metadata: '+key)
    with np.load(verified(report['motion']), allow_pickle=False) as z:
        arrays = {k:z[k].copy() for k in z.files}
    with np.load(verified(baseline['motion']), allow_pickle=False) as z:
        original = {k:z[k].copy() for k in z.files}
    for key in ('source_camera_epoch_ns', 'source_frame_indices', 'timestamps_seconds',
                'nominal_playback_times_seconds', 'segment_names', 'native_sampled_positions_m',
                'native_sampled_orientations_wxyz'):
        if not np.array_equal(arrays[key], original[key]):
            raise ValueError('Repair changed source observations or clock: '+key)
    clock = source_clock(arrays, report['frames'])
    names = arrays['segment_names'].tolist()
    positions, quats = arrays['native_sampled_positions_m'], arrays['native_sampled_orientations_wxyz']
    hands, all_passed = {}, True
    for side in ('left', 'right'):
        detail = report['hands'][side]
        if detail.get('status') == 'FAIL_HAND_DIAGNOSTIC':
            if report['status'] != FAILURE_STATUS or not detail.get('reason'):
                raise ValueError('Unexplained hand failure')
            hands[side] = {'status':'FAIL_DERIVED_HAND_DIAGNOSTIC', 'reason':detail['reason']}
            all_passed = False
            continue
        q = arrays[side+'_qpos_xyzw']
        if q.shape != (report['frames'],29) or not np.isfinite(q).all():
            raise ValueError('Malformed/nonfinite derived hand states')
        if not np.array_equal(q[:,:7], original[side+'_qpos_xyzw'][:,:7]):
            raise ValueError('Original final palm changed')
        urdf = verified(report['urdfs'][side]); joint_names = arrays[side+'_finger_joint_names'].tolist()
        limits = {j.attrib['name']:j.find('limit') for j in ET.parse(urdf).getroot().findall('joint')
                  if j.attrib['type']=='revolute'}
        if len(joint_names)!=22 or set(joint_names)!=set(limits):
            raise ValueError('Changed physical finger joint mapping')
        for i, name in enumerate(joint_names):
            if np.any(q[:,7+i]<float(limits[name].attrib['lower'])-1e-8) or np.any(q[:,7+i]>float(limits[name].attrib['upper'])+1e-8):
                raise ValueError('Original robot joint limits violated')
        links, fp, fq = hand_fk(urdf, q, joint_names)
        if (links != arrays[side+'_link_names'].tolist()
                or not np.allclose(fp, arrays[side+'_positions_m'], atol=1e-12, rtol=0)
                or not np.allclose(fq, arrays[side+'_quaternions_wxyz'], atol=1e-12, rtol=0)):
            raise ValueError('Stored derived FK differs from actual original robot model')
        targets = []
        for chain in native_chains(names, side):
            for i, idx in enumerate(chain):
                vector = (positions[:,chain[i+1]]-positions[:,idx] if i < 2 else
                    Rotation.from_quat(quats[:,idx], scalar_first=True).apply([0,1 if side=='left' else -1,0]))
                targets.append(vector/np.linalg.norm(vector, axis=-1, keepdims=True))
        targets = np.stack(targets, axis=1)
        chains = [['thumb_MC','thumb_PP','thumb_DP','thumb_fingertip']] + [
            [f'{f}_PP',f'{f}_MP',f'{f}_DP',f'{f}_fingertip'] for f in ('index','middle','ring','pinky')]
        indices = [[links.index(side+'_'+name) for name in chain] for chain in chains]
        vectors = np.diff(fp[:,indices,:], axis=2).reshape(len(fp),15,3)
        directions = vectors/np.linalg.norm(vectors, axis=-1, keepdims=True)
        errors = np.degrees(np.arccos(np.clip(np.sum(directions*targets, axis=-1),-1,1)))
        maximum = float(errors.max())
        severe = baseline['hands'][side]['finger_direction_max_error_deg'] > GATES['severe_baseline_definition_deg']
        limit = GATES['previously_severe_hand_final_max_deg'] if severe else GATES['all_final_direction_max_deg']
        speed = float((abs(np.diff(q[:,7:], axis=0))/np.diff(arrays['timestamps_seconds'])[:,None]).max())
        diag = continuity(q, arrays['timestamps_seconds'])
        converged = detail['robust_solver']['all_selected_frames_converged']
        direction_passed = maximum <= limit and converged and speed <= 6+1e-7
        if (abs(detail['post_regularization_direction_errors']['all_errors']['max_deg']-maximum) > 1e-7
                or detail['direction_fit_gate']['maximum_allowed_deg'] != limit
                or detail['direction_fit_gate']['passed'] != direction_passed
                or detail['finger_speed_gate']['passed'] != (speed <= 6+1e-7)):
            raise ValueError('Repair outcome contradicts independently computed direction/speed gate')
        continuity_passed = diag['palm_step_deg_max'] <= 15+1e-4 and diag['finger_step_deg_max'] <= 8+1e-4
        if not continuity_passed and report['status'] == SOURCE_STATUS:
            raise ValueError('Successful repair violates unchanged original continuity gate')
        passed = direction_passed and continuity_passed
        all_passed = all_passed and passed
        hands[side] = {'passed':passed, 'direction_max_deg':maximum,
            'direction_median_deg':float(np.median(errors)), 'direction_p95_deg':float(np.percentile(errors,95)),
            'direction_limit_deg':limit, 'maximum_scalar_finger_speed_rad_s':speed,
            'palm_step_deg_max':diag['palm_step_deg_max'], 'finger_step_deg_max':diag['finger_step_deg_max'],
            'source_and_palm_exact':True, 'all_frame_fk_verified':len(fp)}
    expected = SOURCE_STATUS if all_passed else FAILURE_STATUS
    expected_repair = ('PASS_ROBUST_DIRECTION_AND_CONTINUITY_DIAGNOSTICS' if all_passed
                       else 'FAIL_ROBUST_DIRECTION_OR_CONTINUITY_DIAGNOSTICS')
    if report['status'] != expected or repair['status'] != expected_repair:
        raise ValueError('Declared overall repair status contradicts independent gates')
    return {'passed':all_passed, 'clock':clock, 'hands':hands, 'source_and_persona_exact':True,
            'new_solver_wall_seconds':repair['new_repair_total_wall_seconds_before_report_write']}


def validate_pilots():
    """Actual new hand and G1 replay plus bound human visual review; no mock PASS."""
    from actionsense_direct_native_humanoid import load_humanoid_tracks
    from replay_actionsense_direct_native_isaac6 import load_direct_native_replay
    refs = []
    for sid in ('S00_split2_label010', 'S00_split2_label026'):
        for kind in ('hands', 'humanoid'):
            directory = ROOT/'data/isaac/actionsense_robust_fingers'/sid/(kind+'_attempt01')
            evidence = directory/('replay_evidence.json' if kind == 'hands' else 'render_evidence.json')
            review_path = directory/'visual_review_root01.json'
            review, actual = read(review_path), read(evidence)
            if (review.get('sample_id') != sid or review.get('actual_visual_inspection') is not True
                    or not review.get('status','').startswith('PASS_SAMPLED')
                    or review.get('full_video_decode') != 'PASS'):
                raise ValueError('First-two actual reviewed replay prerequisite not satisfied')
            bound = review.get('source_replay_evidence', review.get('source_render_evidence', review.get('render_evidence')))
            if not bound or verified(bound) != evidence.resolve():
                raise ValueError('Visual review does not bind this actual replay')
            if kind == 'hands':
                load_direct_native_replay(evidence)
            else:
                if actual.get('status') not in ('PASS', 'PASS_PENDING_VISUAL_INSPECTION'):
                    raise ValueError('First-two actual humanoid renderer did not succeed')
                bound_fit = actual['humanoid_retarget_evidence']
                tracks = load_humanoid_tracks(verified(bound_fit))
                if tracks.frame_count != 176 or tracks.metadata['sample_id'] != sid:
                    raise ValueError('First-two humanoid source identity/frame mismatch')
            refs.extend([artifact(evidence), artifact(review_path)])
    return refs


def make_plan(path, require_pilots=False):
    if Path(path).exists():
        raise FileExistsError('Previous plan retained')
    manifest_path = ROOT/'manifests/actionsense.json'
    samples = read(manifest_path)['samples']
    if len(samples) != 100 or len({s['sample_id'] for s in samples}) != 100:
        raise ValueError('Need the frozen 100 unique source identities')
    clock_path = ROOT/'outputs/actionsense_direct_native/source_clock100_audit01.json'
    quat_path = ROOT/'outputs/actionsense_direct_native/native_quaternion100_audit01.json'
    clock = {r['sample_id']:r for r in read(clock_path)['samples']}
    quats = {r['sample_id']:r for r in read(quat_path)['samples']}
    rows = []
    for sample in samples:
        sid = sample['sample_id']
        row = {'sample_id':sid, 'user_id':sample['user_id'], 'semantic_action':sample['action'],
            'explicit_persona':sample.get('explicit_persona',{}), 'temporary_condition':sample.get('condition',{}),
            'clock_audit':clock[sid], 'quaternion_audit':quats[sid]}
        if sid in FIRST:
            baseline_path = ROOT/'data/processed/actionsense_direct_native'/sid/'attempt01/native_evidence.json'
        else:
            record_path = ROOT/'outputs/actionsense_direct_native/cohort_state03'/sid/'native-fit.json'
            record = read(record_path); row['original_native_stage_record'] = artifact(record_path)
            if record['sample_id'] != sid or record['user_id'] != sample['user_id']:
                raise ValueError('Original cohort record identity mismatch')
            if record['status'] == 'FAIL':
                if record.get('failure_kind') not in SOURCE_FAILURES:
                    raise ValueError('Unknown source failure requires review before planning')
                if (record['failure_kind']=='SOURCE_NATIVE_NONUNIT_ORIENTATION') == quats[sid]['original_gate_passed']:
                    raise ValueError('Original failure classification contradicts quaternion audit')
                row.update(disposition='RETAINED_SOURCE_FAILURE', failure_kind=record['failure_kind'])
                rows.append(row)
                continue
            if record['status'] != 'PASS_TECHNICAL_STAGE_ONLY':
                raise ValueError('Original native stage is not final')
            baseline_path = verified(record['output_report'])
        source, timing = validate_baseline(baseline_path, sample, clock[sid])
        if quats[sid]['original_gate_passed'] is not True:
            raise ValueError('Baseline success contradicts native quaternion audit')
        row.update(baseline=artifact(baseline_path), baseline_motion=source['motion'],
                   source_frames=source['frames'], clock=timing)
        if sid in RETAINED:
            existing = ROOT/'data/processed/actionsense_robust_fingers'/sid/RETAINED[sid]/'native_evidence.json'
            check = verify_repair(existing, baseline_path)
            row.update(disposition='RETAINED_ROBUST_PASS' if check['passed'] else 'RETAINED_ROBUST_FAILURE',
                       retained_repair=artifact(existing), independent_check=check)
        else:
            output = ROOT/'data/processed/actionsense_robust_fingers'/sid/'batch100_attempt01'
            if output.exists():
                raise FileExistsError('Batch output already exists; keep previous plan/results')
            row.update(disposition='PENDING_ROBUST_FIT', output=str(output))
        rows.append(row)
    counts = dict(Counter(r['disposition'] for r in rows))
    if counts != {'PENDING_ROBUST_FIT':88, 'RETAINED_ROBUST_PASS':3,
                  'RETAINED_ROBUST_FAILURE':1, 'RETAINED_SOURCE_FAILURE':8}:
        raise ValueError('Unexpected source cohort; review exact membership: '+str(counts))
    pilots = validate_pilots() if require_pilots else []
    result = {'schema':SCHEMA, 'status':'FROZEN_CPU_PLAN' if require_pilots else 'DRAFT_NOT_EXECUTABLE',
        'created_utc':utc(), 'manifest':artifact(manifest_path), 'clock_audit':artifact(clock_path),
        'native_quaternion_audit':artifact(quat_path), 'samples':rows, 'sample_count':100,
        'counts':counts, 'new_cpu_fit_count':88, 'first_two_actual_replay_prerequisites':pilots,
        'scripts':{n:artifact(ROOT/'scripts'/f'{n}.py') for n in BOUND_SCRIPTS},
        'packages':{n:importlib.metadata.version(n) for n in ('numpy','scipy','pin')},
        'python_executable':str(Path(sys.executable)), 'predeclared_gates':GATES,
        'gpu_execution_implemented':False, 'source_files_modified':False,
        'overall_scope':'Derived robot finger fits in native source world; no source environment or physical/task success.',
        'personalized_goal_state_task_success':'NOT_EVALUATED'}
    fresh(path, result)
    return result


def downstream_prepare_command(row, source_path):
    route = row['clock']['route']
    module = 'replay_actionsense_native_vfr.py' if route == 'VFR' else 'replay_actionsense_direct_native_isaac6.py'
    output = Path(row['output']).parent/('batch100_vfr_prepared01' if route == 'VFR' else 'batch100_cfr_prepared01')
    return [str(ROOT/'.venv-direct3d/bin/python'), str(ROOT/'scripts'/module),
            '--native-evidence',str(source_path), '--prepare-only','--output',str(output)]


def execute(plan_path, state, maximum, timeout):
    plan = read(plan_path)
    if plan.get('schema') != SCHEMA or plan.get('status') != 'FROZEN_CPU_PLAN':
        raise ValueError('Drafts cannot run; freeze only after actual first-two G1 review')
    if plan['predeclared_gates'] != GATES:
        raise ValueError('Plan gates differ from frozen solver')
    for package, version in plan['packages'].items():
        if importlib.metadata.version(package) != version:
            raise ValueError('CPU dependency version changed: '+package)
    state.mkdir(parents=True, exist_ok=True)
    binding = state/'plan_binding.json'
    if binding.exists():
        if read(binding) != artifact(plan_path):
            raise ValueError('State is bound to a different plan')
    else:
        fresh(binding, artifact(plan_path))
    completed = 0
    with lock(state/'cpu_worker.lock') as acquired:
        if not acquired:
            raise RuntimeError('Another CPU worker owns this cohort')
        for row in plan['samples']:
            if completed >= maximum:
                break
            if (state/'STOP_SYSTEM_FAILURE.json').exists():
                raise RuntimeError('Retained unknown/system failure requires review')
            if row['disposition'] != 'PENDING_ROBUST_FIT':
                continue
            record_path = state/row['sample_id']/'repair.json'
            if record_path.exists():
                record = read(record_path)
                if record.get('plan') != artifact(plan_path) or record.get('baseline') != row['baseline']:
                    raise ValueError('Stored CPU record is bound to another plan/source')
                verify_repair(verified(record['output_report']), verified(row['baseline']))
                continue
            claim = record_path.parent/'claim.json'
            if claim.exists() or Path(row['output']).exists():
                raise RuntimeError('Retained incomplete attempt needs explicit audit; no automatic overwrite/adoption')
            for ref in plan['scripts'].values():
                verified(ref)
            for ref in plan['first_two_actual_replay_prerequisites']:
                verified(ref)
            for key in ('manifest', 'clock_audit', 'native_quaternion_audit'):
                verified(plan[key])
            baseline_path = verified(row['baseline']); verified(row['baseline_motion'])
            command = [plan['python_executable'],str(verified(plan['scripts']['actionsense_robust_fingers'])),
                       '--baseline',str(baseline_path),'--output',row['output']]
            fresh(claim, {'plan':artifact(plan_path), 'baseline':row['baseline'], 'command':command, 'started_utc':utc()})
            log = record_path.parent/'repair.log'; started = time.monotonic(); error = None; code = None; check = None
            try:
                with log.open('x') as stream:
                    env = os.environ.copy(); env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                    code = run_subprocess(command, ROOT, env, stream, timeout)
                output_path = Path(row['output'])/'native_evidence.json'
                check = verify_repair(output_path, baseline_path)
                if code != (0 if check['passed'] else 2):
                    raise ValueError('Process exit does not match independently checked result')
                status = 'PASS_REPAIRED_HAND_ENGINEERING_GATES' if check['passed'] else 'FAIL_SOURCE_ROBOT_DIRECTION_OR_CONTINUITY_FIT'
            except Exception as exc:
                status = 'STOP_SYSTEM_OR_UNCLASSIFIED_FAILURE'; error = str(exc)
            record = {'status':status,'sample_id':row['sample_id'],'user_id':row['user_id'],
                'plan':artifact(plan_path),'baseline':row['baseline'],'returncode':code,'log':artifact(log),
                'elapsed_cpu_process_and_validation_seconds':time.monotonic()-started,'independent_validation':check,
                'failure_reason':error,'gpu_launched':False,'personalized_goal_state_task_success':'NOT_EVALUATED'}
            output_path = Path(row['output'])/'native_evidence.json'
            if output_path.exists():
                record['output_report'] = artifact(output_path)
            if check and check['passed']:
                record['downstream_prepare_command_not_executed'] = downstream_prepare_command(row, output_path)
                record['downstream_gate'] = 'CFR explicit 1ms gate' if row['clock']['route']=='CFR' else 'VFR requires source-epoch video + all-link actual-time USD verification'
            fresh(record_path, record)
            if error:
                fresh(state/'STOP_SYSTEM_FAILURE.json', {'status':'STOPPED_REQUIRES_REVIEW','record':artifact(record_path)})
                raise RuntimeError(error)
            completed += 1
            print(json.dumps({'sample_id':row['sample_id'],'status':status}), flush=True)
    return completed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--freeze',action='store_true',help='Require actual first-two hands/G1 replay and visual review')
    p.add_argument('--execute',action='store_true'); p.add_argument('--state',type=Path)
    p.add_argument('--max-actions',type=int,default=1); p.add_argument('--timeout-seconds',type=int,default=180)
    a = p.parse_args()
    if a.execute:
        if a.freeze or not a.state or not 1 <= a.max_actions <= 88 or not 1 <= a.timeout_seconds <= 900:
            p.error('Explicit state and bounded CPU action/timeout limits required')
        print(execute(a.plan.resolve(),a.state.resolve(),a.max_actions,a.timeout_seconds))
    else:
        result = make_plan(a.plan.resolve(),require_pilots=a.freeze)
        print(json.dumps({'status':result['status'],'counts':result['counts']}))


if __name__ == '__main__':
    main()
