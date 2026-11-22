"""Independent same-gloss calibration record for both hands circling together (COMPUTER, two-handed variation 1).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames of the reading's movement window both hands are measured, the left one
as its mirror image, as the checker measures them: the open handshape, palm forward, fingers up, the place, and each hand's
loops in the frontal plane (enclosed area over the reference circle; the standstill the checker counts from is a robot
execution requirement and is not applied here). Whatever the retarget does not support comes from the source reading.
Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, _loops, in_location, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_circle' or contract.get('hands') != 'mirrored':
        raise ValueError('Use the calibration script of this contract family')
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if (reading['gloss'] != contract['source_condition']['semantic_action'] or reading['sample_id'] != calibration_id
            or reading.get('asl_lex_entry') != contract['form']):
        raise ValueError('Calibration reading must be the same gloss, sample and form as the contract calibration example')
    try:
        folder = sample_dir(calibration_id)
    except FileNotFoundError:
        folder = None  # not every WLASL clip has a packaged humanoid retarget
    rows, source_frames, meta = [], [], None
    if folder is not None:
        meta = json.loads((folder / 'sample.json').read_text())
        a.scene_dir.mkdir(parents=True, exist_ok=False)
        spec = build_scene(a.scene_dir / 'initial.usda', two_hands=True)
        motion = folder / 'robot_motion.npz'
        with np.load(motion) as z:
            right, left = set(z['right_link_names'].tolist()), set(z['left_link_names'].tolist())
            links = {n: ('/World/Hand/' + n if n in right else '/World/LeftHand/' + n if n in left else n)
                     for n in [*z['g1_link_names'].tolist(), *right, *left]}
            pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
            source_frames = z['source_frame_indices'].tolist()
            # hand-hand contact is not part of this family; the retarget's link set need not carry every collider body
            measured = {**spec, 'links': links, 'base': {'position_m': pelvis}, 'hand_hulls': None}
            rows = [measurements(f, measured) for f in frames_two_hands(z, links)]
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['movement_frames'])]
    hands = {'right': [rows[i] for i in window], 'left': [rows[i]['left'] for i in window]}
    seen = reading['visible']
    summary = {}

    def judged(name, test, seen_ok, what):
        fractions = {side: float(np.mean([bool(test(r)) for r in rs])) if rs else 0. for side, rs in hands.items()}
        summary[name] = fractions
        if window and min(fractions.values()) >= MIN_FRACTION:
            return 'MET'
        note = f"retarget meets it in {min(fractions.values()):.0%} of window frames" if window else 'no packaged retarget for this sample'
        return f'MET_BY_SOURCE_READING ({what}; {note})' if seen_ok else f'NOT_MET ({note})'

    axes = {'yz': [1, 2], 'xz': [0, 2], 'xy': [0, 1]}[c['circle_plane']]
    loops = {side: float(_loops(np.array([r['palm_center_body_m'] for r in rs])[:, axes], c['circle_radius_min_m'])) if len(rs) > 2 else None
             for side, rs in hands.items()}
    summary['loops_reference'] = loops
    seen_loops = seen.get('loops', {})
    loops_ok = all(v is not None and abs(v) >= c['circles_min'] for v in loops.values())
    shapes, palms, fingers = seen.get('handshapes', {}), seen.get('palm_orientation', {}), seen.get('finger_direction', {})
    status = {
        f"handshape_{c['handshape']}": judged('handshape', lambda r: HANDSHAPES[c['handshape']](r, c),
                                              all(shapes.get(s) in ('5', 'open-8') for s in ('right', 'left')), f'reading: {shapes}'),
        'palm_forward': judged('palm_forward', lambda r: r['palm_normal_body'][0] >= c['palm_forward_min'],
                               all(str(palms.get(s, '')).endswith('(forward)') for s in ('right', 'left')), f'reading: {palms}'),
        'fingers_up': judged('fingers_up', lambda r: r['metacarpal_body'][2] >= c['fingers_up_min'],
                             all(str(fingers.get(s, '')).startswith('up') for s in ('right', 'left')), f'reading: {fingers}'),
        'location': judged('location', lambda r: in_location(r, c), True, f"reading: {seen.get('height')}, {seen.get('lateral')}"),
        'loops_each_hand': ('MET' if loops_ok else
                            f"MET_BY_SOURCE_READING (reading: {seen_loops}; retarget reference loops {loops})"
                            if all(seen_loops.get(s, 0) >= c['circles_min'] for s in ('right', 'left')) and seen.get('plane') == 'frontal'
                            else f'NOT_MET (reading: {seen_loops}; retarget {loops})'),
        'both_hands_together': ('MET_BY_SOURCE_READING' if seen.get('both_hands_move') and reading.get('loop_frames', {}).get('right')
                                and reading.get('loop_frames', {}).get('left') else 'NOT_MET'),
        'phase_relation': f"NOT_SCORED (reading: {seen.get('phase_relation')})",
        'circle_start': ('THRESHOLD_FROM_ROBOT: loops are counted from a 0.2 s standstill at most 0.03 m/s (an execution requirement, '
                         'as in COMPUTER variation 2), not applied to the source.'),
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': ({'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                      'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts'],
                      'window_frames': len(window)}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_summary': summary,
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i],
                             **{side: {'palm_center_body_m': r['palm_center_body_m'], 'palm_normal_body': r['palm_normal_body'],
                                       'metacarpal_body': r['metacarpal_body'],
                                       'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in r['fingers'].items()},
                                       'finger_spread_rad': r['finger_spread_rad'], 'thumb_extension_m': r['thumb_extension_m']}
                                for side, r in (('right', rows[i]), ('left_mirrored', rows[i]['left']))}}
                            for i in window],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
