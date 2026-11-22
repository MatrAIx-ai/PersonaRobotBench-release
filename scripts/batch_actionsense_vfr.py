#!/usr/bin/env python3
"""Explicit bounded VFR cohort; reuse successful native fits, preserve CFR failures.

Plans require two completed source-clock pilots. Only source rows with a frozen
successful native-hand diagnostic and an actual CFR clock failure are admitted.
Rasterization is an intermediate stage; source-epoch video and USD are separate
mandatory stages. This driver does not change source observations or CFR files.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from actionsense_repair_motion import artifact, verified
from actionsense_direct_native_quality import quality_summary
from batch100_signing import fresh_json as fresh
from batch100_signing_cohort import lock, run_subprocess

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'actionsense_source_epoch_cohort_v1'
FIRST = {'S00_split2_label016', 'S02_split2_label000'}
GOOD = 'PASS_TECHNICAL_STAGE_ONLY'
ORDER = ['prepare', 'hands-raster', 'hands-retime', 'hands-finalize',
         'humanoid', 'humanoid-raster', 'humanoid-retime', 'humanoid-finalize']
GPU = {'hands-raster', 'humanoid-raster'}
LANES = {'cpu': [s for s in ORDER if s not in GPU], 'isaac': [s for s in ORDER if s in GPU]}
DEPENDENCIES = dict(zip(ORDER[1:], ORDER[:-1]))
SCRIPTS = ['batch_actionsense_vfr', 'replay_actionsense_native_vfr', 'finalize_actionsense_vfr',
           'retime_epoch_video', 'actionsense_native_vfr_humanoid', 'render_actionsense_native_vfr',
           'actionsense_direct_native_humanoid', 'actionsense_direct_native_quality',
           'actionsense_native_humanoid', 'actionsense_native_humanoid_continuity',
           'humanoid_source_retarget', 'scene_motion_tracks', 'render_humanoid_motion_only',
           'replay_v2d_isaac6', 'batch100_signing_cohort']


def read(path):
    return json.loads(Path(path).read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def admit(native_record, clock_record, source, quaternion_row):
    """Numerical hand diagnostics are a gate, never a finger-fidelity claim."""
    if native_record.get('status') != GOOD or native_record.get('stage') != 'native-fit':
        return False
    if (clock_record.get('status') != 'FAIL' or clock_record.get('stage') != 'prepare-hands'
            or clock_record.get('failure_kind') != 'SOURCE_NON_CFR_CLOCK'):
        return False
    if source.get('status') != 'PARTIAL_NATIVE_SENSOR_DERIVED_ROBOT_HANDS':
        return False
    if any(source.get('hands', {}).get(s, {}).get('status') != 'DERIVED_ROBOT_DIAGNOSTIC'
           for s in ('left', 'right')) or quaternion_row.get('original_gate_passed') is not True:
        return False
    for r in (native_record, clock_record, quaternion_row):
        if r.get('sample_id') != source['sample_id'] or r.get('user_id') != source['user_id']:
            raise ValueError('Eligibility records belong to different source identities')
    return True


def sample_paths(sid):
    hands = ROOT/'data/isaac/actionsense_native_vfr'/sid/'batch100_vfr_attempt01'
    body = ROOT/'data/isaac/actionsense_native_vfr_humanoid'/sid/'batch100_vfr_attempt01'
    return {'prepare': ROOT/'data/processed/actionsense_native_vfr'/sid/'batch100_vfr_prepared01',
            'hands-raster': hands/'raster', 'hands-retime': hands/'video', 'hands-finalize': hands/'final',
            'humanoid': ROOT/'data/processed/actionsense_native_vfr_humanoid'/sid/'batch100_vfr_attempt01',
            'humanoid-raster': body/'raster', 'humanoid-retime': body/'video', 'humanoid-finalize': body/'final',
            'config': ROOT/'outputs/actionsense_direct_native/vfr/batch100'/f'{sid}_config01.json'}


def pilot_proof(sid):
    from finalize_actionsense_vfr import load_accepted_tracks
    refs = []
    for route in ('actionsense_native_vfr', 'actionsense_native_vfr_humanoid'):
        base = ROOT/'data/isaac'/route/sid/'final_vfr01'
        evidence = base/'vfr_evidence.json'; tracks = load_accepted_tracks(evidence)
        review_path = base/'visual_review_root01.json'; review = read(review_path)
        if (tracks.metadata['sample_id'] != sid or review.get('status') != 'PASS_SAMPLED_RENDER_VISIBILITY_ONLY'
                or review.get('actual_visual_inspection') is not True
                or review.get('vfr_evidence') != artifact(evidence)):
            raise ValueError('Each first-two route requires a genuine, bound sampled visual review')
        refs += [artifact(evidence), artifact(review_path)]
    return refs


def make_plan(path, cfr_plan_path, cfr_state):
    if path.exists():
        raise FileExistsError('Retain previous VFR plans')
    cfr_plan = read(cfr_plan_path); verified(cfr_plan['manifest'])
    clock_path = ROOT/'outputs/actionsense_direct_native/source_clock100_audit01.json'
    quaternion_path = ROOT/'outputs/actionsense_direct_native/native_quaternion100_audit01.json'
    clock = {r['sample_id']: r for r in read(clock_path)['samples']}
    quaternions = {r['sample_id']: r for r in read(quaternion_path)['samples']}
    prerequisite = [ref for sid in sorted(FIRST) for ref in pilot_proof(sid)]
    rows, excluded = [], []
    for original in cfr_plan['samples']:
        sid = original['sample_id']
        if sid in FIRST:
            continue
        npath = cfr_state/sid/'native-fit.json'; cpath = cfr_state/sid/'prepare-hands.json'
        if not npath.exists() or not cpath.exists():
            excluded.append({'sample_id': sid, 'reason': 'No successful native fit followed by recorded CFR clock failure'})
            continue
        nrecord, crecord = read(npath), read(cpath)
        source_path = verified(nrecord['output_report']); source = read(source_path)
        if not admit(nrecord, crecord, source, quaternions[sid]):
            excluded.append({'sample_id': sid, 'reason': 'Not eligible under unchanged native/CFR gate records'})
            continue
        if clock[sid]['unchanged_1ms_gate_passed']:
            raise ValueError('VFR eligibility contradicts source-clock audit')
        # prepare() independently repeats full source/clock validation. Here the
        # source record and every underlying manifest/motion binding stay pinned.
        verified(source['motion']); verified(source['source_manifest'])
        if (source['action'] != original['semantic_action'] or source['frames'] != original['source_frames']
                or source['explicit_persona'] != original['explicit_persona']
                or source['temporary_condition'] != original['temporary_condition']):
            raise ValueError('Manifest source/action/persona/frame binding changed')
        rows.append({k: original[k] for k in ('sample_id', 'user_id', 'semantic_action', 'explicit_persona',
                    'temporary_condition', 'source_frames')} | {
            'native_evidence': artifact(source_path), 'native_success_record': artifact(npath),
            'retained_cfr_failure': artifact(cpath), 'source_motion': source['motion'],
            'clock': clock[sid], 'native_quality': quality_summary(source_path),
            'paths': {k: str(v) for k, v in sample_paths(sid).items()}})
    if not rows:
        raise ValueError('No eligible remaining source-clock rows')
    result = {'schema': SCHEMA, 'status': 'PLAN_ONLY', 'created_utc': utc(),
              'cfr_plan': artifact(cfr_plan_path), 'manifest': cfr_plan['manifest'],
              'clock_audit': artifact(clock_path), 'quaternion_audit': artifact(quaternion_path),
              'first_two_prerequisite_evidence': prerequisite, 'excluded_completed_first2': sorted(FIRST),
              'scripts': {name: artifact(ROOT/'scripts'/f'{name}.py') for name in SCRIPTS},
              'samples': rows, 'sample_count': len(rows), 'total_source_frames': sum(r['source_frames'] for r in rows),
              'other_source_rows_excluded': excluded, 'stages': ORDER, 'lanes': LANES,
              'gpu_launched_by_plan': False, 'source_status': 'PARTIAL_NATIVE_FINGER_FIDELITY_UNVALIDATED',
              'primary_metric': 'NOT_EVALUATED', 'scene_geometry_generated': False,
              'fit_gates': {'wrist_position_m': .02, 'wrist_rotation_rad': .2, 'engineering_speed_rad_s': 6.},
              'limitations': [
                  'The original CFR gate remains FAIL. Every accepted VFR output requires original integer epochs, exact frame order, lossless raster decode equality and every-link USD FK at actual capture times.',
                  'Native hand-fit technical diagnostics do not establish finger fidelity; large direction IK and regularization deviations remain reported for each source.',
                  'Only actual raster subprocesses hold the shared Isaac lock; CPU stages and idle watch do not hold a GPU lock.',
                  'No raw/CFR output is rewritten. Source-specific humanoid fit failure stays failed; unknown errors stop this VFR cohort.',
                  'Every new video still requires actual sampled visual inspection. No semantic, physical, balance, contact or persona-conditioned goal success is claimed.',
                  'No source scene, camera registration or task-object model is generated by this neutral native-motion route.']}
    fresh(path, result)
    return result


def stage_report(paths, stage):
    filename = {'prepare': 'preparation.json', 'hands-raster': 'replay_evidence.json',
                'hands-retime': 'retime_evidence.json', 'hands-finalize': 'vfr_evidence.json',
                'humanoid': 'retarget_evidence.json', 'humanoid-raster': 'render_evidence.json',
                'humanoid-retime': 'retime_evidence.json', 'humanoid-finalize': 'vfr_evidence.json'}[stage]
    return Path(paths[stage])/filename


def command(row, stage):
    p = {k: Path(v) for k, v in row['paths'].items()}
    env = '.venv-direct3d'; output = p[stage]
    if stage == 'prepare':
        script, args = 'replay_actionsense_native_vfr', ['--native-evidence', verified(row['native_evidence']), '--prepare-only']
    elif stage == 'hands-raster':
        env = '.venv-isaac6-v2d'; script, args = 'replay_actionsense_native_vfr', ['--prepared', stage_report(p, 'prepare')]
    elif stage.endswith('-retime'):
        side = stage.split('-')[0]
        motion = p['prepare']/'prepared_hands.npz' if side == 'hands' else p['humanoid']/'humanoid_motion.npz'
        key = 'source_camera_epoch_ns' if side == 'hands' else 'source_timestamps_ns'
        script, args = 'retime_epoch_video', ['--input-video', p[f'{side}-raster']/'replay.mp4', '--timestamps', motion, '--timestamps-key', key]
    elif stage.endswith('-finalize'):
        side = stage.split('-')[0]; env = '.venv-isaac6-v2d'
        script, args = 'finalize_actionsense_vfr', ['--raster-evidence', stage_report(p, f'{side}-raster'),
            '--retime-evidence', stage_report(p, f'{side}-retime'), '--kind', side]
    elif stage == 'humanoid':
        from actionsense_native_vfr_humanoid import make_config
        make_config(stage_report(p, 'hands-finalize'), verified(row['native_evidence']), p['config'])
        script, args = 'actionsense_native_vfr_humanoid', ['--config', p['config']]
    elif stage == 'humanoid-raster':
        env = '.venv-isaac6-v2d'; script, args = 'render_actionsense_native_vfr', ['--humanoid-evidence', stage_report(p, 'humanoid')]
    else:
        raise ValueError('Unknown VFR stage')
    return [str(ROOT/env/'bin/python'), str(ROOT/'scripts'/f'{script}.py'), *map(str, args), '--output', str(output)]


def validate(stage, report, row):
    count = row['source_frames']
    if stage.endswith('-retime'):
        if (report.get('status') != 'PASS_CAPTURE_PTS_AND_LOSSLESS_DECODE_ORDER'
                or report.get('frames') != count or report.get('decoded_frame_md5_all_equal') is not True
                or report.get('maximum_pts_error_ns', 501) > 500):
            raise ValueError('Video timing/pixel preservation failed')
        return
    if (report.get('sample_id'), report.get('user_id'), report.get('semantic_action', report.get('action'))) != (
            row['sample_id'], row['user_id'], row['semantic_action']):
        raise ValueError('Stage source identity/action mismatch')
    expected = {'prepare': 'PASS_CPU_NATIVE_VFR_PREPARATION', 'hands-raster': 'PASS',
                'humanoid': 'PASS_KINEMATIC_TARGET_FIT', 'humanoid-raster': 'PASS_PENDING_VISUAL_INSPECTION',
                'hands-finalize': 'PASS_SOURCE_EPOCH_VIDEO_USD_AND_KINEMATIC_REPLAY',
                'humanoid-finalize': 'PASS_SOURCE_EPOCH_VIDEO_USD_AND_KINEMATIC_REPLAY'}
    if report.get('status') != expected[stage] or report.get('source_frames') != count:
        raise ValueError('Need complete technical stage result')
    if stage in GPU and (report.get('frames_written') != count or report.get(
            'full_sequence_replayed' if stage == 'hands-raster' else 'full_source_sequence_rendered') is not True):
        raise ValueError('Incomplete actual raster sequence')
    if stage == 'humanoid':
        d = report['diagnostics']; speed = d['engineering_joint_speed_constraints']
        if (not report['target_fit_gate']['passed'] or d['converged_frames'] != count
                or speed['predeclared_cap_rad_s'] != 6. or speed['violating_interval_joint_count']):
            raise ValueError('Unchanged humanoid fit/speed gates failed')
    if stage.endswith('-finalize'):
        d = report['usd_validation']
        if (d['status'] != 'PASS_EVERY_SOURCE_EPOCH_AND_LINK_FK' or d['source_frames_verified'] != count
                or report.get('source_motion_or_epochs_modified') is not False
                or report.get('original_cfr_gate') != 'NOT_PASSED_REQUIRES_EXPLICIT_VFR'):
            raise ValueError('Final source-clock USD acceptance incomplete')


def next_stage(records, lane):
    for stage in LANES[lane]:
        if stage in records:
            continue
        if stage not in DEPENDENCIES or records.get(DEPENDENCIES[stage], {}).get('status') == GOOD:
            return stage
    return None


def records_for(state, row):
    records = {}
    for stage in ORDER:
        path = state/row['sample_id']/f'{stage}.json'; claim = path.with_suffix('.claim.json')
        if path.exists():
            records[stage] = read(path)
            if records[stage]['status'] == GOOD:
                verified(records[stage]['output_report'])
        elif claim.exists():
            try:
                os.kill(read(claim)['pid'], 0)
            except ProcessLookupError:
                raise RuntimeError(f'Interrupted VFR stage retained: {claim}')
            records[stage] = {'status': 'RUNNING'}
    return records


def perform(plan, plan_path, state, row, stage, timeout):
    base = state/row['sample_id']; base.mkdir(parents=True, exist_ok=True)
    record_path = base/f'{stage}.json'; log = base/f'{stage}.log'; start = time.monotonic()
    fresh(base/f'{stage}.claim.json', {'pid': os.getpid(), 'created_utc': utc(), 'plan': artifact(plan_path)})
    output = stage_report(row['paths'], stage); result = {}; code = None; kind = None
    try:
        for ref in [plan['manifest'], *plan['scripts'].values(), row['native_evidence'], row['native_success_record'],
                    row['retained_cfr_failure'], row['source_motion']]:
            verified(ref)
        if Path(row['paths'][stage]).exists():
            raise FileExistsError('Previous untracked stage retained; no overwrite or automatic adoption')
        argv = command(row, stage); env = os.environ.copy()
        env.update(OMP_NUM_THREADS='4', OMNI_KIT_ACCEPT_EULA='YES')
        context = lock(ROOT/'outputs/scale100/isaac_queue.lock', blocking=True) if stage in GPU else nullcontext(True)
        with context as acquired:
            if not acquired:
                raise RuntimeError('Isaac stage lock unavailable')
            with log.open('x') as stream:
                code = run_subprocess(argv, ROOT, env, stream, timeout)
        result = read(output) if output.exists() else {}
        if code != 0:
            raise RuntimeError('Stage subprocess returned nonzero')
        validate(stage, result, row); status = GOOD
    except Exception as error:
        result = read(output) if output.exists() else {}
        status = 'FAIL'
        kind = ('SOURCE_HUMANOID_FIT_FAILED' if stage == 'humanoid'
                and result.get('target_fit_gate', {}).get('passed') is False else 'SYSTEM_OR_UNCLASSIFIED_FAILURE')
        message = f'{type(error).__name__}: {error}'
    record = {'status': status, 'stage': stage, 'sample_id': row['sample_id'], 'user_id': row['user_id'],
              'semantic_action': row['semantic_action'], 'plan': artifact(plan_path), 'native_evidence': row['native_evidence'],
              'native_quality': row['native_quality'], 'retained_cfr_failure': row['retained_cfr_failure'],
              'returncode': code, 'output_report': artifact(output) if output.exists() else None,
              'log': artifact(log) if log.exists() else None, 'failure_kind': kind,
              'wall_seconds_including_queue_wait': time.monotonic()-start, 'stage_timeout_seconds': timeout,
              'overall_status': 'PARTIAL_NATIVE_SENSOR_AND_FINGER_FIDELITY_UNVALIDATED',
              'primary_metric': 'NOT_EVALUATED', 'visual_review': 'PENDING' if stage.endswith('-finalize') else 'NOT_APPLICABLE'}
    if status == 'FAIL':
        record['error'] = message
    fresh(record_path, record)
    if kind == 'SYSTEM_OR_UNCLASSIFIED_FAILURE':
        try:
            fresh(state/'STOP_SYSTEM_FAILURE.json', {'status': 'STOPPED_REQUIRES_REVIEW', 'record': artifact(record_path)})
        except FileExistsError:
            pass
    print(json.dumps({'sample_id': row['sample_id'], 'stage': stage, 'status': status, 'failure_kind': kind}), flush=True)


def execute(plan_path, state, lane, maximum, watch, idle_timeout, stage_timeout):
    plan = read(plan_path)
    if plan.get('schema') != SCHEMA or not 1 <= plan['sample_count'] <= 53:
        raise ValueError('Require frozen bounded remaining VFR plan')
    for ref in [*plan['first_two_prerequisite_evidence'], *plan['scripts'].values()]:
        verified(ref)
    state.mkdir(parents=True, exist_ok=True); binding = state/'plan_binding.json'; ref = artifact(plan_path)
    if not binding.exists():
        try:
            fresh(binding, ref)
        except FileExistsError:
            pass
    if read(binding) != ref:
        raise ValueError('State belongs to a different frozen plan')
    count = 0; last = time.monotonic()
    with lock(state/f'{lane}_worker.lock') as acquired:
        if not acquired:
            raise RuntimeError('Duplicate VFR lane worker')
        while count < maximum:
            if (state/'STOP_SYSTEM_FAILURE.json').exists():
                raise RuntimeError('VFR system failure retained; stop pending review')
            candidate = next(((row, stage) for row in plan['samples']
                              if (stage := next_stage(records_for(state, row), lane))), None)
            if candidate:
                perform(plan, plan_path, state, *candidate, stage_timeout)
                count += 1; last = time.monotonic(); continue
            if not watch or time.monotonic()-last >= idle_timeout:
                break
            time.sleep(2)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--cfr-plan', type=Path, default=ROOT/'outputs/actionsense_direct_native/cohort_remaining98_plan05.json')
    parser.add_argument('--cfr-state', type=Path, default=ROOT/'outputs/actionsense_direct_native/cohort_state03')
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--lane', choices=LANES)
    parser.add_argument('--state', type=Path); parser.add_argument('--max-actions', type=int, default=1)
    parser.add_argument('--watch', action='store_true'); parser.add_argument('--idle-timeout-seconds', type=int, default=1800)
    parser.add_argument('--stage-timeout-seconds', type=int, default=900)
    args = parser.parse_args()
    if args.execute:
        if not args.lane or not args.state or not 1 <= args.max_actions <= 1000 or args.stage_timeout_seconds <= 0:
            parser.error('Require explicit lane/state, bounded positive actions and stage timeout')
        print(execute(args.plan.resolve(), args.state.resolve(), args.lane, args.max_actions,
                      args.watch, args.idle_timeout_seconds, args.stage_timeout_seconds))
    else:
        result = make_plan(args.plan.resolve(), args.cfr_plan.resolve(), args.cfr_state.resolve())
        print(json.dumps({'status': result['status'], 'samples': result['sample_count'], 'frames': result['total_source_frames']}))


if __name__ == '__main__':
    main()
