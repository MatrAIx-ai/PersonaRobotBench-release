"""Independent same-gloss calibration record for an index stroke down across the other palm (WHAT, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. On the retarget frames both hands are measured (the left one as its mirror image, hand contact
from the collider hulls): the handshapes, the left palm toward the right, the contact in the reading's contact window and the
stroke of the right hand in its movement window, with the contract's bounds. Whatever the retarget does not support comes
from the source reading. Refuses the query and an example of another form.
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
    if contract.get('family') != 'two_hand_palm_stroke':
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
    flip = np.array([1., -1., 1.])
    gap = lambda r: min(r['hand_regions_m'][f"{c['contact_region']}|{g}"] for g in c['base_regions'])
    contact = [-c['hands_penetration_max_m'] <= gap(rows[i]) <= c['contact_max_m'] for i in touching]
    closest = min((gap(rows[i]) for i in touching), default=None)
    shapes = [HANDSHAPES[c['handshape']](rows[i], c) and HANDSHAPES[c['handshape_base']](rows[i]['left'], c) for i in touching]
    side = [float(np.asarray(rows[i]['left']['palm_normal_body'])[1] * -1.) <= -c['base_palm_side_min'] for i in touching]
    direction = np.asarray(c['stroke_direction_body'], float) / np.linalg.norm(c['stroke_direction_body'])
    first = moving[0] if moving else None
    stroke = max((float(np.linalg.norm(np.subtract(rows[i]['palm_center_body_m'], rows[first]['palm_center_body_m']))) for i in moving), default=0.)
    far = max(moving, key=lambda i: float(np.linalg.norm(np.subtract(rows[i]['palm_center_body_m'], rows[first]['palm_center_body_m']))), default=None)
    cosine = (float(np.subtract(rows[far]['palm_center_body_m'], rows[first]['palm_center_body_m']) @ direction) / max(stroke, 1e-9)
              if far is not None and stroke > 0 else None)
    drift = max((float(np.linalg.norm(np.asarray(rows[i]['left']['palm_center_body_m']) * flip - np.asarray(rows[first]['left']['palm_center_body_m']) * flip))
                 for i in moving), default=0.)
    seen = reading['visible']
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags: f'retarget meets it in {frac(flags):.0%} of contact frames' if flags else 'no packaged retarget frames'
    status = {
        f"handshapes_{c['handshape']}_right_{c['handshape_base']}_left": (
            'MET' if shapes and frac(shapes) >= MIN_FRACTION else
            f"MET_BY_SOURCE_READING (reading: {seen.get('handshapes')}; {note(shapes)})"
            if seen.get('handshapes') == {'right': c['handshape'], 'left': c['handshape_base']} else 'NOT_MET'),
        'left_palm_toward_the_right': ('MET' if side and frac(side) >= MIN_FRACTION else
                                       f"MET_BY_SOURCE_READING (reading: {seen.get('palms', {}).get('left')}; {note(side)})"
                                       if "toward the signer's right" in str(seen.get('palms', {}).get('left')) else 'NOT_MET'),
        'index_on_the_left_palm': ('MET' if contact and any(contact) else
                                   f"MET_BY_SOURCE_READING (reading: {seen.get('contact_surfaces')}; retarget closest {closest})"
                                   if 'palm' in str(seen.get('contact_surfaces', {}).get('left')) and 'index' in str(seen.get('contact_surfaces', {}).get('right'))
                                   else 'NOT_MET'),
        'stroke_down': ('MET' if stroke >= c['stroke_min_m'] and cosine is not None and cosine >= c['stroke_direction_min'] else
                        f"MET_BY_SOURCE_READING (reading: {seen.get('movement')}, {seen.get('stroke_direction')}, {seen.get('stroke_length')}; "
                        f"retarget {stroke:.3f} m)" if seen.get('stroke_direction') == 'down' and 'brushes_down' in str(seen.get('movement')) else 'NOT_MET'),
        'left_hand_stays': ('MET' if moving and drift <= c['base_still_max_m'] else
                            f"MET_BY_SOURCE_READING (reading: {seen.get('base_static_detail')}; retarget drift {drift:.3f} m)"
                            if seen.get('dominant_moves_base_static') else 'NOT_MET'),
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
                      'stroke_m': stroke, 'stroke_direction_cosine': cosine, 'left_drift_m': drift}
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
