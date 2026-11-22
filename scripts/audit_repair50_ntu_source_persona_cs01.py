"""Identity/provenance checks only; camera duplicates are not persona history."""
from pathlib import Path
import argparse, hashlib, json, re
import numpy as np


def identity(sample_id):
    match = re.fullmatch(r'(S\d+)(C\d+)(P\d+)(R\d+)(A\d+)', sample_id)
    assert match, sample_id
    setup, camera, performer, repetition, action = match.groups()
    return performer, (setup, performer, repetition, action), camera


def selected_raw_skeleton(path, tracking_id):
    lines = iter(path.read_text().splitlines()); count = int(next(lines))
    positions, states = [], []
    for frame in range(count):
        selected = None
        for _ in range(int(next(lines))):
            body = next(lines).split(); joints = int(next(lines))
            values = [next(lines).split() for _ in range(joints)]
            if body[0] == tracking_id:
                assert selected is None and joints == 25
                selected = values
        assert selected is not None, f'Missing selected person at frame {frame}'
        positions.append([[float(v) for v in row[:3]] for row in selected])
        states.append([int(row[-1]) for row in selected])
    try:
        next(lines)
        raise AssertionError('Unexpected trailing skeleton records')
    except StopIteration:
        return np.asarray(positions), np.asarray(states)


def audit(root):
    index = json.loads((root/'motion_player/index.json').read_text())['samples']
    source_root = root/'outputs/recheck700_20261015/input/motion_player/bundles/ntu_g1_skeleton_cohort59/samples'
    rows = []
    for number in (605, 606, 607):
        row = next(x for x in index if x['number'] == number)
        sid = row['sample_id']; folder = source_root/sid
        performer, capture, camera = identity(sid)
        metadata = json.loads((folder/'sample.json').read_text())
        result = json.loads((folder/'retarget_result.json').read_text())
        raw = folder/'source.skeleton'; motion = folder/'motion.npz'
        raw_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
        assert raw_sha == result['source_skeleton_sha256'] == metadata['source_skeleton_sha256']
        assert row['user_id'] == result['user_id'] == performer
        assert result['sample_id'] == metadata['sample_id'] == sid
        positions, tracking = selected_raw_skeleton(raw, result['body_tracking_id'])
        with np.load(motion, allow_pickle=False) as z:
            assert np.array_equal(positions, z['source_positions_m'])
            assert np.array_equal(tracking, z['source_tracking_states'])
            assert np.array_equal(z['source_frame_indices'], np.arange(len(positions)))
            clock_sha = hashlib.sha256(z['target_times_seconds'].tobytes()).hexdigest()
            assert np.array_equal(z['target_times_seconds'], np.arange(len(positions))/30)
        duplicates = []; independent = {}
        for candidate in index:
            if candidate['dataset'] != row['dataset']: continue
            person, candidate_capture, candidate_camera = identity(candidate['sample_id'])
            if person != performer: continue
            if candidate_capture == capture:
                if candidate['number'] != number: duplicates.append(candidate['number'])
            else:
                independent.setdefault('_'.join(candidate_capture), []).append(candidate['number'])
        rows.append(dict(id=number, sample_id=sid, user_id=performer,
            evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
            owner='current Codex task 01a0f426-f5da-7f01-95c0-3c322cbe6f02',
            identity_and_raw_source_binding='PASS', raw_skeleton_sha256=raw_sha,
            baseline_motion_sha256=hashlib.sha256(motion.read_bytes()).hexdigest(),
            archived_clock_sha256=clock_sha, frames=len(positions),
            source_timestamps_available=False, clock_provenance='Archived nominal 30 Hz, not measured capture timing',
            body_tracking_id_scope='Sequence-local Kinect tracker, not persistent performer identity',
            same_capture_other_camera_ids_excluded=duplicates,
            independent_same_identity_capture_groups=independent,
            independent_support_motion_measurements='NOT_AUDITED',
            explicit_persona_metadata=result.get('explicit_persona', {}),
            source_persona_success='NOT_VALIDATED', demographic_inference=False))
    return dict(status='PASS_3_IDENTITY_RAW_SOURCE_AND_CAMERA_LEAKAGE_AUDITS',
        scope='Identity/provenance only, not persona preference or task success',
        source_persona_success_claim=False, samples=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); result = audit(Path(__file__).resolve().parents[1])
    with a.output.open('x') as stream: json.dump(result, stream, indent=2)
    print(result['status'])
