"""Independent same-gloss calibration record for a hand coming down from high above onto the other hand's upturned palm and
resting there (GRADUATE, variation 0; scored by score_two_hand_rest).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames of the reading's contact window, with the contract's own bounds: the left
palm up inside the base box, the right palm centre above the left one and the right hand upright (thumb side up); before the
first contact frame, the landing (the right palm centre's highest point within landing_window_s, above where contact begins)
and the high approach (that highest point within high_approach_window_s, in the body frame). The handshapes, the contact
surfaces and the hold come from the source reading (the retarget carries no collider hulls); the loop or arc before the
landing is recorded, not scored. Refuses the query and an example of another form.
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
HIGH = ('chin', 'mouth', 'nose', 'eye', 'head')  # reading words for an approach from at least chin height


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_high_rest':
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
            # Hand-hand contact needs every collider body in the retarget; the surfaces are read from the source frames instead.
            measured = {**spec, 'links': links, 'base': {'position_m': pelvis}, 'hand_hulls': None}
            rows = [measurements(f, measured) for f in frames_two_hands(z, links)]
    landed = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['contact_frames'])]
    real_left = lambda r: (np.asarray(r['left']['palm_center_body_m'], float) * [1., -1., 1.],
                           np.asarray(r['left']['palm_normal_body'], float) * [1., -1., 1.])
    box = c['base_box_body_m']
    base_ok = [real_left(rows[i])[1][2] >= c['palm_up_min'] and all(lo <= v <= hi for v, (lo, hi) in
                                                                    zip(real_left(rows[i])[0], (box['x'], box['y'], box['z'])))
               for i in landed]
    above = [rows[i]['palm_center_body_m'][2] - real_left(rows[i])[0][2] >= c['above_min_m'] for i in landed]
    upright = [rows[i]['thumb_side_body'][2] >= c['thumb_side_up_min'] for i in landed]
    shapes = [HANDSHAPES[c['handshape']](rows[i], c) for i in landed]
    bases = [HANDSHAPES[c['handshape_base']](rows[i]['left'], c) for i in landed]
    fps = float(reading['fps'])
    drop = highest = None
    if landed:
        first = landed[0]
        within = lambda s: [i for i in range(first) if (source_frames[first] - source_frames[i]) / fps <= s + 1e-9]
        drop = max((rows[i]['palm_center_body_m'][2] for i in within(c['landing_window_s'])), default=-np.inf) - rows[first]['palm_center_body_m'][2]
        highest = max((rows[i]['palm_center_body_m'][2] for i in within(c['high_approach_window_s'])), default=-np.inf)
    seen = reading['visible']
    shapes_read, palms, surfaces = seen.get('handshapes', {}), seen.get('palms', {}), seen.get('contact_surfaces', {})
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of contact-window frames' if flags else 'no packaged retarget frames'
    by_reading = lambda ok, text: f'MET_BY_SOURCE_READING ({text})' if ok else f'NOT_MET ({text})'
    measured_or = lambda flags, ok, text: 'MET' if flags and frac(flags) >= MIN_FRACTION else by_reading(ok, f'{text}; {note(flags)}')
    status = {
        f"right_handshape_{c['handshape']}": measured_or(shapes, shapes_read.get('right') == c['handshape'],
                                                         f"reading: {shapes_read.get('right')}, thumb {seen.get('dominant_thumb')}"),
        f"left_handshape_{c['handshape_base']}": measured_or(bases, shapes_read.get('left') == c['handshape_base'],
                                                             f"reading: {shapes_read.get('left')}"),
        'left_palm_up_in_place': measured_or(base_ok, palms.get('left') == 'up' and seen.get('height') == 'lower_chest',
                                             f"reading: left palm {palms.get('left')}, height {seen.get('height')}"),
        'right_hand_above_left': measured_or(above, 'palm' in str(surfaces.get('left')), f"reading: {surfaces}"),
        'upright_on_little_finger_side': measured_or(upright, 'little-finger side down' in str(palms.get('right')),
                                                     f"reading: right {palms.get('right')}"),
        'rests_little_finger_side_on_palm': by_reading('little-finger' in str(surfaces.get('right')) and 'palm' in str(surfaces.get('left'))
                                                       and seen.get('final_contact_hold') is True, f"reading: {surfaces}"),
        'contact_hold': by_reading(seen.get('final_hold_s', 0.) >= c['contact_hold_min_s'] - 1e-9,
                                   f"held {seen.get('final_hold_s')} s, bound {c['contact_hold_min_s']} s"),
        'landing_from_above': ('MET' if drop is not None and drop >= c['landing_drop_min_m'] else
                               by_reading(seen.get('approach_from_above') is True,
                                          f"reading: approach from above {seen.get('approach_from_above')}; retarget drop "
                                          f"{'none' if drop is None else round(float(drop), 3)} m, bound {c['landing_drop_min_m']} m")),
        # An absolute height: measured on the retarget only where its base hand lies in the base box (398's retarget holds both
        # hands about 0.35 m above the source frames' lower chest, so its heights say nothing about the shoulder line).
        'high_approach': ('MET' if highest is not None and highest >= c['high_approach_z_min_m'] and base_ok and frac(base_ok) >= MIN_FRACTION else
                          by_reading(any(w in str(seen.get('approach_peak_height')) for w in HIGH),
                                     f"reading: from {seen.get('approach_peak_height')}; retarget highest "
                                     f"{'none' if highest is None else round(float(highest), 3)} m, bound {c['high_approach_z_min_m']} m, "
                                     f"{'not used: its base hand is in the base box in ' + format(frac(base_ok), '.0%') + ' of contact-window frames' if highest is not None else 'no retarget'}")),
        'loop_before_landing': f"NOT_SCORED (reading: {seen.get('loop')})",
        'base_hand_motion': f"NOT_SCORED (reading: base hand still {seen.get('base_hand_still')})",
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
                      'contact_frames': len(landed), 'landing_drop_m': None if drop is None else float(drop),
                      'highest_before_m': None if highest is None else float(highest)}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'right_palm_center_body_m': rows[i]['palm_center_body_m'],
                             'left_palm_center_body_m': real_left(rows[i])[0].tolist(), 'left_palm_normal_body': real_left(rows[i])[1].tolist(),
                             'right_thumb_side_body': rows[i]['thumb_side_body']} for i in landed],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
