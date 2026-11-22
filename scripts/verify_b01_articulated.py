"""Recheck B01 evidence, measured joint/pose consistency and decoded replay files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from b01_task_catalog import ARTICULATED_IDS, task_group
from interaction_scoring import score
from summarize_b01 import summarize, digest


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(batch, controls, allow_partial=False):
    batch_bytes = batch.read_bytes()
    jobs = json.loads(batch_bytes)
    require(jobs['phase'] == 'astra', 'Expected Astra batch')
    numbers = [r['clip'] for r in jobs['rows']]
    require(len(set(numbers)) == len(numbers), 'Duplicate sample IDs')
    require(set(numbers) <= set(ARTICULATED_IDS), 'Unregistered sample')
    if not allow_partial:
        require(set(numbers) == set(ARTICULATED_IDS), 'Full batch is incomplete')
    require(all(not r['error'] for r in jobs['rows']), 'Batch has execution errors')
    # Revalidate all recorded inference evidence and frozen input hashes.
    summarize([r['episode'] for r in jobs['rows']])
    controls = {r['task_group']: Path(r['episode']) for r in read(controls)['rows'] if r['mode'] == 'reference'}
    results = []
    for row in jobs['rows']:
        episode = Path(row['episode']);evidence = episode/'job/evidence'
        report = read(evidence/'verification.json');spec = read(evidence/'scene.json')
        require(row['report_sha256'] == digest(evidence/'verification.json'), 'Batch report hash differs')
        reference = controls[task_group(row['clip'])]/'job'
        require(digest(evidence/'initial.usda') == digest(reference/'evidence/initial.usda'), 'Model/control initial scenes differ')
        require(digest(episode/'job/scripts/components_articulated.py') == digest(reference/'scripts/components_articulated.py'), 'Model/control physics drivers differ')
        data = read(evidence/'checker_input.json');frames = read(evidence/'measurements.json')
        checker, _, _ = score(spec, read(episode/'job/task_config.json'), data['initial'], frames)
        require(checker == report['task_checker'] and checker['outcome'] == row['task'], 'Strict checker replay differs')
        trace = read(evidence/'trace.json')
        q = np.array([r['joint_position'] for r in trace])
        positions = np.array([r['leaf_position'] for r in trace])
        quaternions = np.array([r['leaf_quaternion_wxyz'] for r in trace])
        robot = np.array([r['robot_q'] for r in trace])
        require(len(trace) == len(frames), 'Trace/measurement lengths differ')
        require(np.isfinite(np.concatenate([q, positions.ravel(), quaternions.ravel(), robot.ravel()])).all(), 'Nonfinite measured state')
        require(np.allclose(q, [r['measurements']['joint_position']['value'] for r in frames], atol=1e-10), 'Checker input differs from recorded physical joint')
        require(np.allclose([r['t'] for r in trace], [r['t'] for r in frames], atol=1e-10), 'Measurement clocks differ')
        require(np.max(np.abs(robot)) <= 1.501, 'Robot joint limit violated')
        drawer = spec['kind'] == 'drawer'
        require(q.min() >= -.001 and q.max() <= (.381 if drawer else np.deg2rad(105)+.001), 'Furniture joint limit violated')
        expected_positions = np.tile(spec['pivot'], (len(q), 1))
        expected_quaternions = np.zeros_like(quaternions);expected_quaternions[:, 0] = 1.
        if drawer:
            expected_positions[:, 0] += q
        else:
            expected_quaternions[:, 0] = np.cos(q/2);expected_quaternions[:, 3] = np.sin(q/2)
        position_error = float(np.linalg.norm(positions-expected_positions, axis=1).max())
        quaternion_error = float(np.minimum(np.linalg.norm(quaternions-expected_quaternions, axis=1),
                                            np.linalg.norm(quaternions+expected_quaternions, axis=1)).max())
        require(position_error < .001 and quaternion_error < .001, 'Recorded object pose is inconsistent with measured joint')
        require(abs(q[-1]-report['final_joint_position']) < 1e-9, 'Final report joint differs')
        require(report['contact_impulse_Ns'] > 0 and max(r['tool_contact_N'] for r in trace) > 0, 'No measured tool contact')
        for key in ['target_joint_commands_after_reset', 'object_pose_updates_after_reset', 'external_object_forces', 'robot_object_constraints']:
            require(report[key] == 0, 'Forbidden object control recorded: '+key)
        replay = episode/'replay01';manifest = read(replay/'render_manifest.json')
        require(manifest['trace_sha256'] == digest(evidence/'trace.json') and
                manifest['report_sha256'] == digest(evidence/'verification.json'), 'Replay input hashes differ')
        require(manifest['renderer_sha256'] == digest(episode/'job/scripts/components_articulated_render.py'), 'Replay renderer hash differs')
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,nb_read_frames,duration', '-of', 'json', str(replay/'replay.mp4')]))['streams'][0]
        require((probe['width'], probe['height'], int(probe['nb_read_frames'])) == (960, 720, 72), 'Replay dimensions or decoded frame count differs')
        require(abs(float(probe['duration'])-manifest['playback_seconds']) < .01, 'Replay duration differs')
        results.append(dict(clip=row['clip'], task=checker['outcome'], final_joint=float(q[-1]), unit=spec['unit'],
            joint_min=float(q.min()), joint_max=float(q.max()), contact_impulse_Ns=report['contact_impulse_Ns'],
            max_position_consistency_error_m=position_error, max_quaternion_consistency_error=quaternion_error,
            decoded_frames=int(probe['nb_read_frames']), replay_sha256=digest(replay/'replay.mp4'),
            inference_audit_sha256=digest(episode/'inference_audit.json')))
    return dict(status='PASS_EVIDENCE_AND_MEASURED_STATE_RECHECK', full_batch=not allow_partial,
                scope='Authored task evidence, joint limits/pose consistency and replay decoding; no source-motion/persona or calibrated contact validation',
                batch_sha256=hashlib.sha256(batch_bytes).hexdigest(), rows=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True);p.add_argument('--controls', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True);p.add_argument('--allow-partial', action='store_true')
    a = p.parse_args();result = verify(a.batch, a.controls, a.allow_partial)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'], ids=len(result['rows']), full_batch=result['full_batch'])))


if __name__ == '__main__':
    main()
