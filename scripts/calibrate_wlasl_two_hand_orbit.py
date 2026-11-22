"""Independent same-gloss calibration record for one fist passing under the other and landing on it (YEAR, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames both hands are measured, the left one as its mirror image: the pass of
the right fist under the left one in the reading's movement window, and the right fist above the left one, thumb side up,
in its contact window, with the contract's own bounds. The contact surfaces, the handshapes and the hold come from the source
reading when the retarget does not support them. Refuses the query and an example of another form.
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
    if contract.get('family') != 'two_hand_orbit_land':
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
    window = lambda ranges: [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in ranges)]
    moving, landed = window(reading['movement_frames']), window(reading['contact_frames'])
    real_left = lambda r: np.asarray(r['left']['palm_center_body_m'], float) * [1., -1., 1.]
    # As the checker: below the left fist after the right fist was above it, measured from its highest earlier frame above it
    # (any retarget frame before; 355 starts with the right fist on top of the left one).
    z = lambda i: rows[i]['palm_center_body_m'][2]
    over_before = lambda i: [j for j in range(i) if z(j) - real_left(rows[j])[2] >= c['above_min_m']]
    under = [i for i in moving if real_left(rows[i])[2] - z(i) >= c['below_min_m']
             and abs(rows[i]['palm_center_body_m'][1] - real_left(rows[i])[1]) <= c['lateral_max_m']
             and over_before(i) and max(z(j) for j in over_before(i)) - z(i) >= c['above_min_m'] + c['below_min_m']]
    above = [rows[i]['palm_center_body_m'][2] - real_left(rows[i])[2] >= c['above_min_m'] for i in landed]
    upright = [rows[i]['thumb_side_body'][2] >= c['thumb_side_up_min'] for i in landed]
    fists = [HANDSHAPES[c['handshape']](rows[i], c) and HANDSHAPES[c['handshape']](rows[i]['left'], c) for i in moving + landed]
    seen = reading['visible']
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of window frames' if flags else 'no packaged retarget frames'
    status = {
        f"handshape_{c['handshape']}_both": ('MET' if fists and frac(fists) >= MIN_FRACTION else
                                             f"MET_BY_SOURCE_READING (reading: {seen.get('handshape')} / {seen.get('handshape_nondominant')}; {note(fists)})"
                                             if (seen.get('handshape'), seen.get('handshape_nondominant')) == (c['handshape'], c['handshape']) else 'NOT_MET'),
        'passes_under_left_fist': ('MET' if under else
                                   f"MET_BY_SOURCE_READING (reading: {seen.get('movement')}; no retarget frame below the bound)"
                                   if 'loop' in str(seen.get('movement')) else 'NOT_MET'),
        'lands_above_left_fist': ('MET' if above and frac(above) >= MIN_FRACTION else
                                  f"MET_BY_SOURCE_READING (reading: {seen.get('end_configuration')}; {note(above)})"
                                  if 'resting on top' in str(seen.get('end_configuration')) else 'NOT_MET'),
        'upright_fist': ('MET' if upright and frac(upright) >= MIN_FRACTION else
                         f"MET_BY_SOURCE_READING (reading: {seen.get('dominant_orientation')}; {note(upright)})"
                         if 'little-finger edge down' in str(seen.get('dominant_orientation')) else 'NOT_MET'),
        'contact_surfaces': ('MET_BY_SOURCE_READING (reading: right ' + str(seen.get('contact_dominant_surface')) + '; left '
                             + str(seen.get('contact_nondominant_surface')) + ')'
                             if 'little-finger' in str(seen.get('contact_dominant_surface')) and 'top' in str(seen.get('contact_nondominant_surface'))
                             else 'NOT_MET'),
        'contact_hold': (f"MET_BY_SOURCE_READING (held {seen.get('contact_hold_s')} s, bound {c['contact_hold_min_s']} s)"
                         if seen.get('contact_hold_s', 0.) >= c['contact_hold_min_s'] - 1e-9 else 'NOT_MET'),
        'left_fist_motion': f"NOT_SCORED (reading: left travel {seen.get('nondominant_travel_m_approx')})",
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
                      'movement_frames': len(moving), 'contact_frames': len(landed), 'frames_under': len(under)}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'right_palm_center_body_m': rows[i]['palm_center_body_m'],
                             'left_palm_center_body_m': real_left(rows[i]).tolist(), 'right_thumb_side_body': rows[i]['thumb_side_body']}
                            for i in moving + landed],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
