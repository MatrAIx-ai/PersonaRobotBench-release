"""Assemble a verified local B07 evaluation record; never closes delivery.

Requires a completed measured episode, frozen-score equality, bound replay,
and an actual-inspection marker. Records command reconstruction explicitly.
No model calls, physics steps, source edits or external writes are performed.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def option(command, flag):
    return command[command.index(flag)+1]


def validated_peak_depths(world, report, episode_sha256, trace_sha256, clock):
    """Require every reported peak and its independent separation bracket."""
    if (report['episode_sha256'] != episode_sha256
            or report['trace_sha256'] != trace_sha256
            or report['cooked_report_sha256'] != world['cooked_recipe']['report_sha256']
            or report['frozen_thresholds_modified'] is not False
            or report['raw_measurements_modified'] is not False):
        raise ValueError('Peak validation input provenance differs')
    def key(row):
        return tuple(row['colliders']), row['frame_index']
    expected = {key(row): row for row in world['pairs_above_tolerance']}
    actual = {key(row): row for row in report['rows']}
    if (len(expected) != len(world['pairs_above_tolerance'])
            or len(actual) != len(report['rows']) or actual.keys() != expected.keys()):
        raise ValueError('Peak validation does not cover every reported pair/frame exactly')
    depths = []
    for identity, row in actual.items():
        original = expected[identity]
        frame = row['frame_index']
        depth = row['sat']['minimum_translation_m']
        bracket = row['boolean_validation']
        if (not isinstance(frame, int) or not 0 <= frame < len(clock)
                or row['time_s'] != float(clock[frame])
                or row['time_s'] != original['time_s']
                or row['reported_fcl_contact_depth_m'] != original['penetration_m']
                or not np.isfinite(depth) or depth < 0
                or row['sat']['overlap'] is not True
                or bracket['original_overlap'] is not True
                or bracket['below_depth_overlap'] is not True
                or bracket['above_depth_overlap'] is not False
                or not np.isfinite(bracket['epsilon_m']) or bracket['epsilon_m'] <= 0):
            raise ValueError('Peak frame/depth or independent separation bracket invalid')
        depths.append(depth)
    return depths


def build(case, interface, worker_status, pipeline):
    summary, spec, worker = read(case/'summary.json'), read(interface), read(worker_status)
    episode = Path(summary['episode'])
    root, e = episode.parent, read(episode)
    if (e['status'] != 'MEASURED_POLICY_EPISODE' or e['completed_model_turns'] < 1
            or e['completed_model_turns'] > e['max_decisions']
            or sha(episode) != summary['episode_sha256']
            or sha(root/'measured_state.npz') != e['trace_sha256']
            or sha(root/'asset_scene.usdc') != e['asset_scene_sha256']):
        raise ValueError('Complete,hash-bound measured episode required')
    if Path(worker['episode']) != root or int(option(worker['command'], '--id')) != e['id']:
        raise ValueError('Worker command belongs to another episode')
    if read(case/'score_recomputed.json') != read(root/'task_checker.private.json'):
        raise ValueError('Frozen score does not recompute exactly')
    binding, replay, world = [read(case/name) for name in (
        'astra_binding.private.json', 'replay_audit.json', 'world_geometry.json')]
    if not binding['local_evidence_bindings_verified'] or not replay['technical_replay_binding_verified']:
        raise ValueError('Model or replay binding verification missing')
    if (replay['source_trace_sha256'] != e['trace_sha256']
            or sha(Path(replay['video'])) != replay['video_sha256']
            or world['trace_sha256'] != e['trace_sha256']
            or world['scene_sha256'] != e['asset_scene_sha256']
            or world['unsupported_colliders'] or world['unmodeled_collision_groups']):
        raise ValueError('Incomplete or mismatched independent geometry/video evidence')
    with np.load(root/'measured_state.npz', allow_pickle=False) as z:
        clock = z['time_s']
        if len(clock) != world['frame_count'] or not np.isfinite(clock).all() or not (np.diff(clock) > 0).all():
            raise ValueError('World audit does not cover the complete recorded clock')
    inspection = read(case/'review6_indices.json')
    if (inspection['manual_review'] != 'SIX_ACTUAL_FRAMES_INSPECTED_WITH_VIEW_IMAGE'
            or inspection['video_sha256'] != replay['video_sha256']
            or len(inspection['items']) != 6
            or sha(case/'review6_samples.jpg') != inspection['contact_sheet_sha256']):
        raise ValueError('Actual inspection of this video is not recorded')
    commands = copy.deepcopy(spec['commands'])
    commands['execute'] = worker['command']
    commands['score'][commands['score'].index('--output')+1] = str(case/'score_recomputed.json')
    command = commands['replay']
    workspace = Path(option(worker['command'], '--root'))
    gpu = option(worker['command'], '--gpu')
    if gpu not in ('0', '1', '6', '7'):
        raise ValueError('Replay reconstruction requires the actual authorized worker GPU')
    k = next(i for i, value in enumerate(command) if value.endswith('/render_v2d_measured_camera.py'))
    command[k] = str(workspace/'.runtime/b07-render-guarded-20261109_01/scripts/render_v2d_measured_camera.py')
    for i, value in enumerate(command):
        if value.startswith('ISAAC_GPU_INDEX='):
            command[i] = 'ISAAC_GPU_INDEX='+gpu
        if value.startswith('PYTHONPATH='):
            command[i] = 'PYTHONPATH='+str(workspace/'.runtime/b07-current/scripts')+':'+str(workspace)
    command.extend(['--gpu', gpu])
    if Path(option(command, '--input')) != root or Path(option(command, '--output')) != Path(replay['video']).parent:
        raise ValueError('Reconstructed replay command has incorrect input/output')
    # Keep reference flags distinct from validated minimum translation depths.
    peaks = case/'peak_depth_validation.json'
    peak_validation_complete = not world['pairs_above_tolerance'] or peaks.is_file()
    contract = read(root/'frozen_contract.json')
    if world['reference_penetration_tolerance_m'] != contract['loaded_penetration_m']:
        raise ValueError('Independent geometry uses a different frozen depth threshold')
    validated_depths = validated_peak_depths(
        world, read(peaks), sha(episode), e['trace_sha256'], clock) if peaks.is_file() else []
    independent_depth_failure = any(value > contract['loaded_penetration_m'] for value in validated_depths)
    physical_quality = 'FAIL' if independent_depth_failure else e['physical_quality']
    physical_failures = [k for k, v in e['physical_checks'].items() if not v]
    if independent_depth_failure:
        physical_failures.append('independent_whole_body_depth_at_verified_peak')
    return dict(schema='b07_local_evaluation_record.v1', id=e['id'], owner=e['owner'], batch=e['batch'],
        source_binding=e['source_binding'], Task=e['task_status'], Persona=e['persona_status'],
        PhysicalQuality=physical_quality, raw_frozen_checker_physical_quality=e['physical_quality'],
        raw_frozen_checker_missing=e.get('physical_quality_missing', []), metrics=e['metrics'],
        task_failed_checks=[k for k, v in e['task_checks'].items() if not v],
        physical_failed_checks=physical_failures,
        episode=str(episode), episode_sha256=sha(episode), trace_sha256=e['trace_sha256'],
        completed_model_turns=e['completed_model_turns'], horizon_s=e['horizon_s'],
        frame_count=len(clock), commands=commands,
        command_provenance=dict(execute='Exact terminal worker command',
            score_and_replay='Reconstructed from frozen pipeline and candidate interface',
            pipeline_sha256=sha(pipeline), interface_sha256=sha(interface)),
        contract_canonical_sha256=e['contract_sha256'], contract_file_sha256=sha(root/'frozen_contract.json'),
        model_binding_report_sha256=sha(case/'astra_binding.private.json'),
        world_report_sha256=sha(case/'world_geometry.json'),
        world_reference_pairs_above_tolerance=len(world['pairs_above_tolerance']),
        peak_validation_complete=peak_validation_complete,
        peak_validation_report_sha256=sha(peaks) if peaks.is_file() else None,
        independent_depth_threshold_m=contract['loaded_penetration_m'],
        largest_minimum_translation_among_selected_reported_peaks_m=max(validated_depths) if validated_depths else None,
        depth_validation_scope='Selected reported peak frames;not an all-frame SAT maximum',
        video_sha256=replay['video_sha256'], decoded_video_frames=replay['decoded_frame_count'],
        reviewed_video_frames=6, review_sheet_sha256=sha(case/'review6_samples.jpg'),
        local_evidence_ready=peak_validation_complete, delivery_complete=False,
        publication='PENDING_COMPLETE_MILESTONE', assignment='PENDING_COMPLETE_MILESTONE',
        builder_sha256=sha(Path(__file__)), new_model_calls=0, new_physics_steps=0,
        scope='A local evaluation record with retained failures/uncertainties;not delivery closure or hardware/persona acceptance')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'interface', 'worker-status', 'pipeline', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    result = build(args.case, args.interface, args.worker_status, args.pipeline)
    raw = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with args.output.open('x') as stream:
        stream.write(raw+'\n')
    print(json.dumps({k: result[k] for k in ('id', 'Task', 'Persona', 'PhysicalQuality',
                                           'local_evidence_ready', 'delivery_complete')}))
