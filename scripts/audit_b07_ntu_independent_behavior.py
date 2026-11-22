"""Verify released NTU support skeletons independently of each held-out query.

Descriptive measurements only; no preference, persona criterion, human success,
or cross-embodiment calibration is inferred. Nominal30Hz is not capture timing.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_b07_astra_evidence import canonical, read, sha
from audit_repair50_ntu_source_persona_cs01 import identity, selected_raw_skeleton


def track_inventory(raw):
    lines = iter(raw.read_text().splitlines())
    frames, counts = int(next(lines)), Counter()
    for frame in range(frames):
        seen = set()
        for _ in range(int(next(lines))):
            tracking_id = next(lines).split()[0]
            if tracking_id in seen:
                raise ValueError('Duplicate tracker in one raw frame')
            seen.add(tracking_id)
            counts[tracking_id] += 1
            if int(next(lines)) != 25:
                raise ValueError('Expected25 raw NTU joints')
            for _ in range(25):
                next(lines)
    if next(lines, None) is not None:
        raise ValueError('Unexpected trailing raw skeleton records')
    return frames, dict(counts)


def audit(root, source_samples):
    manifest = {str(x['sample_id']): x for x in read(root/'manifests/ntu120.json')['samples']}
    results = []
    for number in (605, 606, 607):
        handoff_path = root/f'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_{number}/policy_input.json'
        handoff = read(handoff_path)
        binding = handoff['binding']
        query, query_capture, _ = identity(binding['query_id'])
        if query != binding['user_id'] or canonical(manifest[binding['query_id']]) != binding['source_record_sha256']:
            raise ValueError('Query binding differs')
        seen_captures, records = set(), []
        for support in handoff['support']:
            sid = support['support_id']
            performer, capture, camera = identity(sid)
            if (performer != query or capture == query_capture or capture in seen_captures
                    or support['semantic_action'] in handoff['history_protocol']['heldout_actions']
                    or canonical(manifest[sid]) != support['source_record_sha256']):
                raise ValueError('Support identity, capture, heldout-action or manifest binding differs')
            seen_captures.add(capture)
            folder = source_samples/sid
            record = dict(support_id=sid, independent_capture=list(capture), camera=camera,
                          source_record_sha256=support['source_record_sha256'])
            try:
                released = manifest[sid]
                raw = (root/released['files']['skeleton']).resolve(strict=True)
                validation = released['provenance'].get('skeleton_validation')
                digest = sha(raw)
                if not (digest == released['provenance']['skeleton_sha256'] and released['user_id'] == performer):
                    raise ValueError('Released raw support identity/hash differs')
                frame_count, tracks = track_inventory(raw)
                if frame_count != released['num_frames']:
                    raise ValueError('Released manifest frame count differs')
                if validation is not None and not (digest == validation['sha256']
                        and validation['sample_id'] == sid and frame_count == validation['num_frames']
                        and tracks == validation['track_observation_counts']):
                    raise ValueError('Released auxiliary skeleton inventory differs')
                complete_tracks = [key for key, value in tracks.items() if value == frame_count]
                if len(complete_tracks) != 1:
                    raise ValueError('Ambiguous performer tracking;cannot infer a raw body selection')
                tracking_id = complete_tracks[0]
                points, tracking = selected_raw_skeleton(raw, tracking_id)
                if len(points) != frame_count:
                    raise ValueError('Released raw frame/track inventory differs')
                clock = np.arange(len(points))/30
                clock_sha = __import__('hashlib').sha256(clock.tobytes()).hexdigest()
                motion = folder/'motion.npz'
                retarget_crosscheck = 'NOT_AVAILABLE_NOT_REQUIRED_FOR_RAW_SUPPORT_DESCRIPTORS'
                motion_sha = None
                if (folder/'sample.json').exists() and (folder/'retarget_result.json').exists() and motion.exists():
                    metadata, retarget = read(folder/'sample.json'), read(folder/'retarget_result.json')
                    if not (digest == metadata['source_skeleton_sha256'] == retarget['source_skeleton_sha256']
                            and retarget['sample_id'] == metadata['sample_id'] == sid
                            and retarget['user_id'] == performer and retarget['body_tracking_id'] == tracking_id):
                        raise ValueError('Retarget archive source binding differs')
                    with np.load(motion, allow_pickle=False) as z:
                        if not (np.array_equal(points, z['source_positions_m'])
                                and np.array_equal(tracking, z['source_tracking_states'])
                                and np.array_equal(z['source_frame_indices'], np.arange(len(points)))
                                and np.array_equal(z['target_times_seconds'], clock)):
                            raise ValueError('Retarget source arrays or nominal clock differ')
                    retarget_crosscheck, motion_sha = 'EXACT_SOURCE_ARRAYS_AND_CLOCK', sha(motion)
                if not np.isfinite(points).all():
                    raise ValueError('Nonfinite support positions')
                hands = {}
                for name, joint in [('left', 7), ('right', 11)]:
                    valid = (tracking[:, joint] == 2) & (tracking[:, 0] == 2)
                    relative = points[:, joint]-points[:, 0]
                    segment_valid = valid[:-1] & valid[1:]
                    distances = np.linalg.norm(np.diff(relative, axis=0), axis=1)
                    hands[name] = dict(fully_tracked_root_and_hand_frames=int(valid.sum()),
                        fully_tracked_consecutive_segments=int(segment_valid.sum()),
                        sum_valid_consecutive_root_relative_path_m=float(distances[segment_valid].sum()),
                        maximum_valid_consecutive_displacement_m=float(distances[segment_valid].max()) if segment_valid.any() else None,
                        missing_tracking_segments_not_bridged=True)
                record.update(status='RAW_ARRAYS_AND_NOMINAL_CLOCK_VERIFIED', frames=len(points),
                    raw_skeleton_sha256=digest, raw_path=str(raw), motion_sha256=motion_sha,
                    raw_track_inventory=tracks, selected_sequence_local_tracking_id=tracking_id,
                    optional_retarget_crosscheck=retarget_crosscheck, nominal_clock_sha256=clock_sha,
                    nominal_clock_origin='Frame order divided by nominal30Hz;not measured capture timestamps',
                    hand_path_descriptors=hands)
            except (OSError, ValueError, AssertionError, KeyError) as error:
                record.update(status='UNVERIFIED', error=f'{type(error).__name__}: {error}')
            records.append(record)
        results.append(dict(id=number, handoff_sha256=sha(handoff_path), support_count=len(records),
            verified_support_count=sum(x['status']=='RAW_ARRAYS_AND_NOMINAL_CLOCK_VERIFIED' for x in records),
            same_capture_other_cameras_excluded=True, heldout_actions_excluded=True, records=records,
            persona_status='UNVERIFIED', executable_persona_criteria_added=0))
    return dict(schema='b07_ntu_independent_support_measurements.v2', samples=results,
        source_samples=str(source_samples), auditor_sha256=sha(Path(__file__)),
        scope=__doc__, original_arrays_and_timestamps_modified=False, new_model_calls=0, new_physics_steps=0,
        remaining_gaps=['Cross-embodiment feature calibration on independent support records',
                        'Validated measured robot behavior adapter',
                        'Consistent and violating persona controls'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'source-samples', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    result = audit(args.root, args.source_samples)
    raw = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open('x') as f:
        f.write(raw+'\n')
    print(json.dumps([dict(id=x['id'], support_count=x['support_count'],
                          verified=x['verified_support_count']) for x in result['samples']]))
