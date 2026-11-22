"""Independent same-gloss calibration record for two F hands that start and end together (FAMILY, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames both hands are measured (the left one as its mirror image, hand contact
from the collider hulls): the handshapes and the palms at the start and end contacts, the index-side and little-finger-side
contacts and the parting in between, with the contract's bounds. Whatever the retarget does not support comes from the source
reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, measurements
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
    if contract.get('family') != 'two_hand_arc_meet':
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
            if not set(spec['hand_hulls']) <= set(links):
                raise ValueError('The retarget lacks hand or forearm bodies needed for hand-hand contact')
            pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
            source_frames = z['source_frame_indices'].tolist()
            rows = [measurements(f, {**spec, 'links': links, 'base': {'position_m': pelvis}}) for f in frames_two_hands(z, links)]
    window = lambda ranges: [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in ranges)]
    start, arc, end = window(reading['start_contact_frames']), window(reading['arc_frames']), window(reading['end_contact_frames'])
    flip = np.array([1., -1., 1.])
    real_left = lambda r: (np.asarray(r['left']['palm_center_body_m']) * flip, np.asarray(r['left']['palm_normal_body']) * flip)
    band = lambda r, key: -c['hands_penetration_max_m'] <= r['hand_regions_m'][key] <= c['contact_max_m']
    shapes = [HANDSHAPES[c['handshape']](rows[i], c) and HANDSHAPES[c['handshape']](rows[i]['left'], c) for i in start + end]
    forward = [rows[i]['palm_normal_body'][0] >= c['palm_forward_min'] and real_left(rows[i])[1][0] >= c['palm_forward_min'] for i in start]
    back = [rows[i]['palm_normal_body'][0] <= -c['palm_back_min'] and real_left(rows[i])[1][0] <= -c['palm_back_min'] for i in end]
    touch_start = [band(rows[i], 'index_side|index_side') for i in start]
    touch_end = [band(rows[i], 'little_side|little_side') for i in end]
    parted = max((float(np.linalg.norm(np.asarray(rows[i]['palm_center_body_m']) - real_left(rows[i])[0])) for i in arc), default=0.)
    seen = reading['visible']
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of its frames' if flags else 'no packaged retarget frames'
    status = {
        f"handshape_{c['handshape']}_both": ('MET' if shapes and frac(shapes) >= MIN_FRACTION else
                                             f"MET_BY_SOURCE_READING (reading: {seen.get('handshapes')}; {note(shapes)})"
                                             if seen.get('handshapes') == {'right': c['handshape'], 'left': c['handshape']} else 'NOT_MET'),
        'palms_forward_at_the_start': ('MET' if forward and frac(forward) >= MIN_FRACTION else
                                       f"MET_BY_SOURCE_READING (reading: {seen.get('palms', {}).get('start')}; {note(forward)})"
                                       if str(seen.get('palms', {}).get('start')).startswith('forward') else 'NOT_MET'),
        'index_sides_touch_at_the_start': ('MET' if touch_start and any(touch_start) else
                                           f"MET_BY_SOURCE_READING (reading: {seen.get('start_relation')})"
                                           if 'index' in str(seen.get('start_relation')) and 'touch' in str(seen.get('start_relation')) else 'NOT_MET'),
        'hands_part': ('MET' if parted >= c['apart_min_m'] else
                       f"MET_BY_SOURCE_READING (reading: {seen.get('arc')}; retarget {parted:.3f} m)"
                       if 'wider than the shoulders' in str(seen.get('arc')) else 'NOT_MET'),
        'palms_toward_the_body_at_the_end': ('MET' if back and frac(back) >= MIN_FRACTION else
                                             f"MET_BY_SOURCE_READING (reading: {seen.get('palms', {}).get('end')}; {note(back)})"
                                             if str(seen.get('palms', {}).get('end')).startswith('toward the body') else 'NOT_MET'),
        'little_finger_sides_touch_at_the_end': ('MET' if touch_end and any(touch_end) else
                                                 f"MET_BY_SOURCE_READING (reading: {seen.get('end_relation')})"
                                                 if 'little-finger' in str(seen.get('end_relation')) and 'touch' in str(seen.get('end_relation')) else 'NOT_MET'),
        'path_between': f"NOT_SCORED (reading: {seen.get('arc')})",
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
                      'start_frames': len(start), 'arc_frames': len(arc), 'end_frames': len(end), 'max_palm_separation_m': parted}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
