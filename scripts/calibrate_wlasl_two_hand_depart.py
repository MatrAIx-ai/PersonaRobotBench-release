"""Independent same-gloss calibration record for finger contact followed by a departure (BEFORE, two-handed variation 1; THIN,
variation 0, whose contract also scores the direction of the departure).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames both hands are measured, the left one as its mirror image, with hand-hand
contact from the collider hulls: the handshapes, the palms, the finger contact in the reading's contact window and the
departure of the right hand from the still left hand in its movement window, with the contract's bounds. Whatever the retarget
does not support comes from the source reading. Refuses the query and an example of another form.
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
    if contract.get('family') != 'two_hand_depart':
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
    touching, moving = window(reading['contact_frames']), window(reading['movement_frames'])
    real_left = lambda r: np.asarray(r['left']['palm_center_body_m'], float) * [1., -1., 1.]
    pair = f"{c['contact_region']}|{c['base_region']}"
    contact = [-c['hands_penetration_max_m'] <= rows[i]['hand_regions_m'][pair] <= c['contact_max_m'] for i in touching]
    closest = min((rows[i]['hand_regions_m'][pair] for i in touching), default=None)
    end = touching[-1] if touching else None
    reach = max((float(np.linalg.norm(np.subtract(rows[i]['palm_center_body_m'], rows[end]['palm_center_body_m']))) for i in moving), default=0.)
    direction = np.asarray(c['depart_direction_body'], float) / np.linalg.norm(c['depart_direction_body']) if 'depart_direction_body' in c else None
    far = max(moving, key=lambda i: float(np.linalg.norm(np.subtract(rows[i]['palm_center_body_m'], rows[end]['palm_center_body_m']))), default=None)
    cosine = (float(np.subtract(rows[far]['palm_center_body_m'], rows[end]['palm_center_body_m']) @ direction) / max(reach, 1e-9)
              if direction is not None and far is not None and reach > 0 else None)
    drift = max((float(np.linalg.norm(real_left(rows[i]) - real_left(rows[end]))) for i in moving), default=0.)
    shapes = [HANDSHAPES[c['handshape']](rows[i], c) and HANDSHAPES[c['handshape']](rows[i]['left'], c) for i in touching]
    palms = ([rows[i]['palm_normal_body'][0] <= -c['palm_back_min'] and rows[i]['left']['palm_normal_body'][0] <= -c['palm_back_min'] for i in touching]
             if 'palm_back_min' in c else [])
    seen = reading['visible']
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of contact frames' if flags else 'no packaged retarget frames'
    status = {
        f"handshape_{c['handshape']}_both": ('MET' if shapes and frac(shapes) >= MIN_FRACTION else
                                             f"MET_BY_SOURCE_READING (reading: {seen.get('handshapes')}; {note(shapes)})"
                                             if seen.get('handshapes') == {'right': c['handshape'], 'left': c['handshape']} else 'NOT_MET'),
        'palms_toward_body': (f"NOT_SCORED (reading: {seen.get('palms')})" if 'palm_back_min' not in c else
                              'MET' if palms and frac(palms) >= MIN_FRACTION else
                              f"MET_BY_SOURCE_READING (reading: {seen.get('palms')}; {note(palms)})"
                              if all(str(v).startswith('toward the body') for v in seen.get('palms', {}).values()) else 'NOT_MET'),
        'finger_contact': ('MET' if contact and any(contact) else
                           f"MET_BY_SOURCE_READING (reading: {seen.get('contact_surfaces')}; retarget closest {closest})"
                           if 'finger' in str(seen.get('contact_surfaces')) else 'NOT_MET'),
        'right_hand_departs': ('MET' if reach >= c['depart_min_m'] else
                               f"MET_BY_SOURCE_READING (reading: {seen.get('movement')}; retarget {reach:.3f} m)"
                               if max(seen.get('dominant_rise_cm_approx', 0), seen.get('dominant_drop_cm_approx', 0)) / 100 >= c['depart_min_m']
                               or 'away' in str(seen.get('movement')) else 'NOT_MET'),
        'left_hand_stays': ('MET' if moving and drift <= c['base_still_max_m'] and drift <= c['base_follow_ratio_max'] * max(reach, 1e-9) else
                            f"MET_BY_SOURCE_READING (reading: {seen.get('base_static_detail')}; retarget drift {drift:.3f} m)"
                            if seen.get('dominant_moves_base_static') else 'NOT_MET'),
        'departure_direction': (f"NOT_SCORED (reading: {seen.get('movement')})" if direction is None else
                                'MET' if cosine is not None and reach >= c['depart_min_m'] and cosine >= c['depart_direction_min'] else
                                f"MET_BY_SOURCE_READING (reading: {seen.get('movement')}; retarget cosine {cosine})"
                                if 'down' in str(seen.get('movement')) and list(direction) == [0., 0., -1.] else 'NOT_MET'),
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
                      'contact_frames': len(touching), 'movement_frames': len(moving), 'closest_contact_m': closest,
                      'right_departure_m': reach, 'left_drift_m': drift, 'departure_direction_cosine': cosine}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))
    print(json.dumps({k: record['retarget'].get(k) for k in ('closest_contact_m', 'right_departure_m', 'left_drift_m')}))


if __name__ == '__main__':
    main()
