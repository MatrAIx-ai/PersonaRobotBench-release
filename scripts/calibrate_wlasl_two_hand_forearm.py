"""Independent same-gloss calibration record for a hand moving along the other forearm (COMPUTER, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both arms, when one exists, and a manual
reading of its source frames. On the retarget frames of the reading's movement window the right palm centre is measured
relative to the left forearm (elbow and wrist links): how far along it from the wrist and how high above its axis, at the start
touch and at the end, and whether the forearm lies across the body; the right handshape with the contract's own bounds.
Whatever the retarget does not reproduce comes from the source reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, _along_forearm, measurements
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
    if contract.get('family') != 'two_hand_forearm_pass':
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
            # Hand-forearm proximity needs every collider body in the retarget; the contact is read from the source frames instead.
            measured = {**spec, 'links': links, 'base': {'position_m': pelvis}, 'hand_hulls': None}
            rows = [measurements(f, measured) for f in frames_two_hands(z, links)]
    window = lambda ranges: [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in ranges)]
    moving, start, end = window(reading['movement_frames']), window(reading['start_touch_frames']), window(reading['end_hold_frames'])
    seen = reading['visible']
    trace = {i: _along_forearm(rows[i]) for i in moving}
    fraction = lambda i: trace[i][0] / trace[i][1]
    lo, hi = c['forearm_height_m']
    across = [trace[i][3][1] >= c['forearm_across_min'] and abs(trace[i][3][2]) <= c['forearm_level_max']
              and rows[i]['left_forearm_body_m']['wrist'][1] <= c['wrist_y_max_m']
              and lo <= (rows[i]['left_forearm_body_m']['wrist'][2] + rows[i]['left_forearm_body_m']['elbow'][2]) / 2 <= hi for i in moving]
    shape = [HANDSHAPES[c['handshape']](rows[i], c) for i in moving]
    height = lambda i: c['above_axis_min_m'] <= trace[i][2] <= c['above_axis_max_m']
    on_start = [height(i) and -c['forearm_margin_m'] <= trace[i][0] <= c['start_fraction_max'] * trace[i][1] for i in start]
    on_end = [height(i) and trace[i][0] <= trace[i][1] + c['forearm_margin_m'] for i in end]
    travel = (max(fraction(j) for j in end) - min(fraction(i) for i in start)) if start and end else None
    own = (max(float((np.asarray(rows[j]['palm_center_body_m']) - rows[i]['palm_center_body_m']) @ trace[i][3]) / trace[i][1]
               for i in start for j in end) if start and end else None)
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of window frames' if flags else 'no packaged retarget frames'
    base = seen.get('base_forearm', {})
    across_note = (f"retarget elbow-to-wrist y {min(-trace[i][3][1] for i in moving):.2f} to {max(-trace[i][3][1] for i in moving):.2f}"
                   if moving else 'no packaged retarget frames')
    status = {
        f"handshape_{c['handshape']}": ('MET' if shape and frac(shape) >= MIN_FRACTION else
                                        f"MET_BY_SOURCE_READING (reading: {seen['handshapes']['right']}; {note(shape)})"
                                        if seen['handshapes']['right'] == c['handshape'] else 'NOT_MET'),
        'forearm_across_body': ('MET' if across and frac(across) >= MIN_FRACTION else
                                f"MET_BY_SOURCE_READING (reading: {base.get('orientation')}, {base.get('height')}; {note(across)}, "
                                f"{across_note})" if 'across the body' in str(base.get('orientation')) else 'NOT_MET'),
        'over_forearm_near_wrist_at_start': ('MET' if on_start and frac(on_start) >= MIN_FRACTION else
                                             f"MET_BY_SOURCE_READING (reading: {seen['contact_surfaces']['start']}; {note(on_start)})"
                                             if 'wrist' in seen['contact_surfaces']['start'] else 'NOT_MET'),
        'over_forearm_toward_elbow_at_end': ('MET' if on_end and frac(on_end) >= MIN_FRACTION else
                                             f"MET_BY_SOURCE_READING (reading: {seen['contact_surfaces']['end']}; {note(on_end)})"
                                             if 'elbow' in seen['contact_surfaces']['end'] else 'NOT_MET'),
        'pass_toward_elbow': (f"MET (retarget: {travel:.2f} of the forearm length relative to its forearm, the palm itself {own:.2f}; "
                              f"bound {c['pass_fraction_min']})" if travel is not None and min(travel, own) >= c['pass_fraction_min'] else
                              f"MET_BY_SOURCE_READING (reading: {seen.get('path_relative_to_forearm')}; pass {seen.get('pass_direction')})"
                              if seen.get('pass_direction') == 'wrist -> elbow' else 'NOT_MET'),
        'pass_duration': (f"MET_BY_SOURCE_READING (reading: start touch {reading['start_touch_frames']}, landing {reading['end_hold_frames'][0][0]} "
                          f"at {reading['fps']} fps; bound {c['pass_window_s']} s)"
                          if (reading['end_hold_frames'][0][0] - reading['start_touch_frames'][0][0]) / reading['fps'] <= c['pass_window_s']
                          else 'NOT_MET'),
        'contact': f"NOT_REQUIRED (reading: {seen.get('contact')}, {seen.get('contact_certainty')})",
        'base_handshape': f"NOT_SCORED (reading: {seen['handshapes']['left']})",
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
                      'movement_frames': len(moving), 'start_frames': len(start), 'end_frames': len(end)}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'along_fraction': fraction(i), 'height_above_axis_m': trace[i][2],
                             'elbow_to_wrist_body': (-trace[i][3]).tolist(), 'left_forearm_body_m': rows[i]['left_forearm_body_m'],
                             'right_palm_center_body_m': rows[i]['palm_center_body_m']} for i in moving],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
