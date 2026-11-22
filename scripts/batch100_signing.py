#!/usr/bin/env python3
"""Stage one explicitly selected AUTSL/WLASL clip; never launch a GPU batch.

Planning and source preparation use CPU only. Every later stage is a separate
invocation, so a caller can serialize GPU jobs and inspect failures. Existing
ten-sample artifacts and manifests are never overwritten. A neutral render is
not a source environment, and hidden anatomy/rooms are not fabricated.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('prepare', 'scene-depth', 'body', 'finalize', 'hand', 'replay', 'humanoid',
          'neutral-render', 'scene-bind')
GPU_STAGES = {'body', 'finalize', 'replay', 'neutral-render', 'scene-depth'}
DEFAULTS = {'autsl': ('signer0_sample515', 'signer2_sample387'),
            'wlasl': ('17712', '17710')}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def artifact(path):
    p = Path(path).resolve()
    return {'path': str(p), 'sha256': sha256(p)}


def checked(ref):
    p = Path(ref['path']).resolve()
    if not p.is_file() or sha256(p) != ref['sha256']:
        raise ValueError(f'Changed/missing artifact: {p}')
    return p


def load_json(path): return json.loads(Path(path).read_text())


def fresh_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f: json.dump(value, f, indent=2); f.write('\n')


def selected_sample(dataset, sample_id):
    if dataset not in DEFAULTS or not re.fullmatch(r'[A-Za-z0-9_-]+', sample_id):
        raise ValueError('Invalid dataset/sample identifier')
    manifest = ROOT / 'manifests' / f'{dataset}.json'
    rows = load_json(manifest)['samples']
    if not 1 <= len(rows) <= 100 or len({s['sample_id'] for s in rows}) != len(rows):
        raise ValueError('Require one unique, bounded cohort of at most 100 samples')
    matches = [s for s in rows if s['sample_id'] == sample_id]
    if len(matches) != 1: raise ValueError('Sample is not uniquely indexed')
    sample = matches[0]
    if not str(sample.get('user_id', '')).strip() or not str(sample.get('action', '')).strip():
        raise ValueError('Released identity and semantic action are required')
    source = (ROOT / sample['files']['video']).resolve()
    expected = sample['provenance'].get('sha256', sample['provenance'].get('video_sha256'))
    if not expected or sha256(source) != expected: raise ValueError('Source video hash mismatch')
    return manifest, sample, source


def sample_paths(dataset, sample_id, attempt):
    if not re.fullmatch(r'attempt[0-9]{2,}', attempt): raise ValueError('Use attemptNN')
    base = ROOT / 'data/v2d/signing100' / dataset / sample_id / attempt
    processed = ROOT / 'data/processed/signing100' / dataset / sample_id / attempt
    rendered = ROOT / 'data/isaac/signing100' / dataset / sample_id / attempt
    return {'source': base / 'source', 'body': base / 'body', 'finalize': base / 'body/final_mhr',
            'hand': base / 'hand', 'replay': rendered / 'accepted_hand_replay',
            'humanoid': processed / 'humanoid', 'neutral-render': rendered / 'humanoid_neutral',
            'scene-depth': base / 'source/moge_clip_run01', 'scene-bind': processed / 'source_frame000000',
            'binding_plan': processed / 'motion_binding_no_environment.json',
            'humanoid_config': processed / 'humanoid_config.json',
            'logs': ROOT / 'outputs/signing100' / dataset / sample_id / attempt / 'logs'}


def probe_source(source):
    d = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,time_base,nb_frames:format=duration',
        '-of', 'json', str(source)]))
    s = d['streams'][0]
    if min(s.get('width', 0), s.get('height', 0)) < 1: raise ValueError('Missing video stream')
    return {**s, 'duration_seconds': float(d['format']['duration']),
            'frame_count_from_header_not_full_decode': int(s['nb_frames']) if s.get('nb_frames', '').isdigit() else None}


def command_for(stage, dataset, sample_id, p):
    options = {
        'prepare': ('.venv-v2d', 'signing_first_prepare.py', ['--dataset', dataset, '--sample', sample_id, '--output', p['source']], None),
        'body': ('.venv-v2d', 'rgb_first_body.py', ['--source', p['source'], '--frames', '0', '--output', p['body']], '.venv-rgb-body-overlay'),
        'finalize': ('.venv-v2d', 'rgb_first_body_finalize.py', ['--source', p['body'], '--output', p['finalize']], '.venv-rgb-body-overlay'),
        'hand': ('.venv-direct3d', 'rgb_first_retarget.py', ['--body', p['body'], '--frames', '0', '--output', p['hand']], None),
        'replay': ('.venv-isaac6-v2d', 'replay_signing_isaac6.py', ['--motion', p['hand'], '--v2d', ROOT.parent/'video_to_data', '--output', p['replay'], '--scene-environment', p['binding_plan']], None),
        'humanoid': ('.venv-direct3d', 'humanoid_source_retarget.py', ['--config', p['humanoid_config'], '--output', p['humanoid']], None),
        'neutral-render': ('.venv-isaac6-v2d', 'render_humanoid_motion_only.py', ['--humanoid-evidence', p['humanoid']/'retarget_evidence.json', '--output', p['neutral-render']], None),
        'scene-depth': ('.venv-v2d', 'rgb_first_moge_video.py', ['--source', p['source'], '--output', p['scene-depth']], '.venv-rgb-moge-overlay'),
        'scene-bind': ('.venv-direct3d', 'bind_source_scene_frame.py', ['--accepted-replay', p['replay']/'replay_evidence.json', '--clip-result', p['scene-depth']/'result.json', '--camera-coordinates', p['hand']/'result.json', '--frame', '0', '--output', p['scene-bind']], None),
    }
    env, script, args, overlay = options[stage]
    return [str(ROOT/env/'bin/python'), str(ROOT/'scripts'/script), *map(str, args)], overlay


def require_identity(report, sample):
    action = report.get('action', report.get('semantic_action'))
    if (report.get('sample_id') != sample['sample_id'] or report.get('user_id') != sample['user_id']
            or action != sample['action']): raise ValueError('Stage identity/action differs from source')


def require_replay(report, sample, frame_count):
    require_identity(report, sample)
    if (report.get('status') != 'PASS' or report.get('full_sequence_replayed') is not True
            or any(report.get(k) != frame_count for k in ('frames_written', 'requested_frames', 'source_frames'))
            or report.get('expected_actors') != ['left', 'right'] or report.get('object_name') is not None):
        raise ValueError('Need a complete passing signing replay, not a preview/placeholder object')


def make_binding_plan(dataset, manifest, sample, p):
    """Legacy replay schema needs a plan; deliberately author NO scene geometry."""
    import numpy as np
    from scene_pilot_environment import bounds_from_points, plan_environment
    hand = load_json(p['hand']/'result.json')
    motion = checked({'path': str(p['hand']/hand['output_file']), 'sha256': hand['output_sha256']})
    with np.load(motion, allow_pickle=False) as z:
        points = np.concatenate([z[f'{s}_frames_wxyz'][..., :3] for s in ('left', 'right')], axis=1)
    plan = plan_environment(dataset=dataset, sample_id=sample['sample_id'], user_id=str(sample['user_id']),
                            motion_bounds=bounds_from_points(points))
    plan.update(boxes=[], scene_type='identity_binding_only_no_geometry',
                sample_manifest=str(manifest.resolve()), sample_manifest_sha256=sha256(manifest),
                source_motion_sha256=sha256(motion), source_environment_reconstructed=False,
                limitations=['No floor, table or unrelated room is added by this binding plan.',
                             'This compatibility plan binds source identity and motion; it is not environment reconstruction.',
                             'Hand replay remains kinematic. Physics and personalized task success are not evaluated.'])
    fresh_json(p['binding_plan'], plan)


def make_humanoid_config(dataset, sample, p):
    from signing_artifacts import verify_signing_source_chain, require_exact_replay_dependencies
    chain = verify_signing_source_chain(sample, p['source'], p['body'], p['hand'])
    replay = load_json(p['replay']/'replay_evidence.json')
    require_replay(replay, sample, chain['original_frame_count'])
    require_exact_replay_dependencies(replay, chain['replay_dependencies'])
    template = load_json(ROOT/'outputs/humanoid_source_pilot/wlasl_config.json')
    config = {k: template[k] for k in ('g1_asset_report', 'g1_converted_usd', 'mhr70_metadata', 'velocity_limit_urdf')}
    for ref in config.values(): checked(ref)
    config.update(accepted_replay=artifact(p['replay']/'replay_evidence.json'), body_result=artifact(p['body']/'result.json'),
        hand_retarget_result=artifact(p['hand']/'result.json'), camera_coordinates=artifact(p['hand']/'result.json'),
        max_nfev=120, wrist_position_gate_m=.02, wrist_rotation_gate_rad=.2)
    # Do not copy a one-sample permission to use offscreen inferred targets.
    fresh_json(p['humanoid_config'], config)


def require_body_intrinsics(paths, sample, descriptor):
    """Check the actual MoGe dependency before loading expensive body models."""
    import math
    import numpy as np
    report = load_json(paths['scene-depth']/'result.json')
    require_identity(report, sample)
    view = descriptor['views'][0]
    if (report.get('status') != 'PASS_CLIP_DEPTH_AND_INTRINSICS_ONLY'
            or report.get('source_video_sha256') != view['video_sha256']):
        raise ValueError('Require passing same-source MoGe intrinsics')
    with np.load(ROOT/view['selected_timestamps_file'], allow_pickle=False) as z:
        indices = z['source_frame_index'].copy()
    frames = report.get('frames', [])
    if len(frames) != len(indices):
        raise ValueError('MoGe intrinsics do not cover all original frames')
    for index, row in enumerate(frames):
        if row['local_frame_zero_based'] != index or row['original_source_frame_zero_based'] != int(indices[index]):
            raise ValueError('MoGe frame ordering differs from source')
        intrinsics = load_json(paths['scene-depth']/'intrinsics'/f'{index:06d}.json')
        if intrinsics != row['predicted_intrinsics']:
            raise ValueError('MoGe per-frame intrinsics differ from recorded result')
        if any(not math.isfinite(float(intrinsics[k])) for k in ('fx', 'fy', 'cx', 'cy')) or min(intrinsics['fx'], intrinsics['fy']) <= 0:
            raise ValueError('Invalid MoGe camera intrinsics')


def run_stage(stage, dataset, sample_id, attempt):
    manifest, sample, source = selected_sample(dataset, sample_id)
    p = sample_paths(dataset, sample_id, attempt)
    target = p['source'] if stage == 'prepare' else p[stage]
    if target.exists(): raise FileExistsError(f'Existing attempt preserved: {target}')
    if stage != 'prepare':
        descriptor = load_json(p['source']/'selected_cameras_1.json'); require_identity(descriptor, sample)
        if checked({'path': descriptor['source_manifest'], 'sha256': descriptor['source_manifest_sha256']}) != manifest.resolve():
            raise ValueError('Prepared manifest path differs')
        view = descriptor['views'][0]
        if checked({'path': view['video_file'], 'sha256': view['video_sha256']}) != source:
            raise ValueError('Prepared source video differs')
        checked({'path': view['selected_timestamps_file'], 'sha256': view['selected_timestamps_sha256']})
    if stage == 'body': require_body_intrinsics(p, sample, descriptor)
    if stage in ('hand', 'replay', 'humanoid'):
        from signing_artifacts import verify_signing_source_chain
        if stage != 'hand': verify_signing_source_chain(sample, p['source'], p['body'], p['hand'])
        elif load_json(p['finalize']/'result.json')['source_result_sha256'] != sha256(p['body']/'result.json'):
            raise ValueError('Final MHR body binding changed')
    if stage == 'replay': make_binding_plan(dataset, manifest, sample, p)
    if stage == 'humanoid': make_humanoid_config(dataset, sample, p)
    command, overlay = command_for(stage, dataset, sample_id, p)
    env = os.environ.copy(); env.update(OMP_NUM_THREADS='4', OMNI_KIT_ACCEPT_EULA='YES')
    if overlay: env['PYTHONPATH'] = str(ROOT/overlay)
    p['logs'].mkdir(parents=True, exist_ok=True)
    log = p['logs']/f'{stage}.log'
    with log.open('x') as stream:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    report_name = {'prepare': 'selected_cameras_1.json', 'replay': 'replay_evidence.json',
                   'humanoid': 'retarget_evidence.json', 'neutral-render': 'render_evidence.json',
                   'scene-bind': 'derived_frame_evidence.json'}.get(stage, 'result.json')
    report_path = target/report_name
    result = load_json(report_path) if report_path.is_file() else {}
    valid = completed.returncode == 0 and report_path.is_file()
    if stage != 'prepare': valid = valid and str(result.get('status', '')).startswith('PASS')
    if stage == 'replay':
        require_replay(result, sample, descriptor['views'][0]['source_frame_range_half_open'][1])
    if stage == 'humanoid': valid = valid and result.get('target_fit_gate', {}).get('passed') is True
    record = {'status': 'PASS_STAGE_ONLY' if valid else 'FAIL', 'stage': stage, 'sample_id': sample_id,
              'returncode': completed.returncode, 'output_report': artifact(report_path) if report_path.exists() else None,
              'log': artifact(log), 'gpu_stage': stage in GPU_STAGES, 'script': artifact(__file__),
              'physical_task_success': 'NOT_EVALUATED', 'visual_review': 'PENDING' if stage in ('replay','neutral-render') else 'NOT_APPLICABLE'}
    fresh_json(p['logs']/f'{stage}_invocation.json', record)
    if not valid: raise RuntimeError(f'Stage failed; preserve output and inspect {log}')
    print(json.dumps(record, indent=2))


def prepare_plan(dataset, sample_ids, attempt, output, prepare_sources=False):
    if Path(output).exists(): raise FileExistsError(f'Existing plan preserved: {output}')
    rows = []
    for sid in sample_ids:
        manifest, sample, source = selected_sample(dataset, sid); p = sample_paths(dataset, sid, attempt)
        if prepare_sources: run_stage('prepare', dataset, sid, attempt)
        commands = []
        for stage in STAGES:
            argv = [str(ROOT/'.venv-scene-tools/bin/python'), str(Path(__file__).resolve()),
                    '--dataset', dataset, '--sample', sid, '--attempt', attempt, '--stage', stage]
            # CPU hand/humanoid need the local MuJoCo/scipy environment.
            if stage in ('hand', 'replay', 'humanoid', 'scene-bind'): argv[0] = str(ROOT/'.venv-direct3d/bin/python')
            commands.append({'stage': stage, 'gpu': stage in GPU_STAGES, 'argv': argv,
                             'shell': shlex.join(argv), 'optional': stage in ('scene-bind', 'neutral-render')})
        rows.append({'sample_id': sid, 'user_id': sample['user_id'], 'semantic_action': sample['action'],
            'explicit_persona': sample.get('explicit_persona', {}), 'source_manifest': artifact(manifest),
            'source_video': {**artifact(source), **probe_source(source)},
            'prepared_descriptor': artifact(p['source']/'selected_cameras_1.json') if prepare_sources else None,
            'paths': {k: str(v) for k,v in p.items()}, 'commands': commands,
            'source_scene_status': 'NOT_ATTEMPTED_REQUIRES_PER_CLIP_VISIBLE_BACKGROUND_MASK_REVIEW',
            'object_stage': 'NOT_APPLICABLE_SIGNING', 'primary_metric': 'NOT_EVALUATED'})
    report = {'status': 'CPU_SOURCES_PREPARED_GPU_NOT_RUN' if prepare_sources else 'COMMAND_PLAN_ONLY',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'dataset': dataset, 'samples': rows,
        'script': artifact(__file__), 'batch_execution': False, 'paid_api': False,
        'limitations': ['Run one stage/sample at a time under the root GPU queue; no automatic100 jobs.',
            'Per-clip body/hand fitting, full frame coverage and visual review must pass before promotion.',
            'scene-depth estimates per-frame depth; scene-bind snapshots one exact source frame. Neither alone builds a scene.',
            'After scene-bind, review foreground masks and run source_scene_geometry.py with a new source-bound config.',
            'A cropped/white backdrop cannot establish a complete source room. Keep unavailable geometry absent.',
            'Neutral humanoid render is a diagnostic and cannot count as source-environment completion.',
            'Current body reconstruction requires per-frame MoGe intrinsics; scene-depth must precede body. This is camera estimation, not a reconstructed room.',
            'No cross-clip scene reuse is authorized by identity, sign or archive URL.']}
    fresh_json(output, report); print(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=tuple(DEFAULTS), required=True)
    p.add_argument('--sample', action='append')
    p.add_argument('--attempt', default='attempt01')
    p.add_argument('--stage', choices=STAGES)
    p.add_argument('--output', type=Path)
    p.add_argument('--prepare-sources', action='store_true')
    a = p.parse_args()
    if a.stage:
        if not a.sample or len(a.sample) != 1 or a.output or a.prepare_sources:
            p.error('Stage execution requires exactly one --sample and no planning flags')
        run_stage(a.stage, a.dataset, a.sample[0], a.attempt)
    else:
        if a.output is None: p.error('Planning requires a new --output JSON')
        ids = a.sample or list(DEFAULTS[a.dataset])
        if not 1 <= len(ids) <= 100 or len(set(ids)) != len(ids): p.error('Require1..100 unique samples')
        prepare_plan(a.dataset, ids, a.attempt, a.output, a.prepare_sources)


if __name__ == '__main__': main()
