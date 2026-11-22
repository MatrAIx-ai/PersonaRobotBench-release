"""Independent same-gloss calibration record for a fingertip on a face site followed by a stroke along the other palm
(SECRETARY, variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists, and a manual
reading of its source frames. The reading names the signing hand; a left-handed example is measured as its mirror image (the
left hand's measurements are mirror images already, so the right-hand bounds apply to them; the base is then the right hand).
On the retarget frames of the reading's windows: the signing hand's shape and its index fingertip against the face site in
the face-contact window; the base hand's shape and palm, the distance between the signing index and middle fingers and the
base palm or fingers, the fingertip's travel along the base palm (less the base hand's own) and the base hand's drift in the
palm-contact window.
Whatever the retarget does not support comes from the source reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_two_hand import frames_two_hands
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import (HAND_REGIONS, HANDSHAPES, WRITING_FINGER_BODIES, hull_signed_distance, measurements,
                                              world_hulls)
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
FLIP = np.array([1., -1., 1.])  # a left-hand measurement is a mirror image: y negated back


def writing_gap(frame, spec, left_handed):
    """Exact smallest signed distance (negative: interpenetration depth) between the collider hulls of the signing hand's
    index and middle fingers (WRITING_FINGER_BODIES) and those of the base hand's palm and fingers: the left hand signs in a
    left-handed example, the right hand in a right-handed one. Every selected pair is computed exactly. Until the Codex review
    of PR #77 this took the minimum of the selected entries of hand_pair_distances, whose single pairs may keep a
    separating-axis lower bound when another pair of the two hands is closer, so it could count a contact the hulls never
    make; and that routine's own exact group has the right hand signing, the wrong side for a left-handed example."""
    sides = world_hulls(frame, spec)
    signing, base = (sides['left'], sides['right']) if left_handed else (sides['right'], sides['left'])
    base_bodies = HAND_REGIONS['palm'] + HAND_REGIONS['fingers']
    return float(min(hull_signed_distance(a, b) for n, a, _ in signing if n in WRITING_FINGER_BODIES
                     for m, b, _ in base if m in base_bodies))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_site_palm_stroke':
        raise ValueError('Use the calibration script of this contract family')
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if (reading['gloss'] != contract['source_condition']['semantic_action'] or reading['sample_id'] != calibration_id
            or reading.get('asl_lex_entry') != contract['form']):
        raise ValueError('Calibration reading must be the same gloss, sample and form as the contract calibration example')
    seen = reading['visible']
    left_handed = seen.get('dominant', 'right') == 'left'
    try:
        folder = sample_dir(calibration_id)
    except FileNotFoundError:
        folder = None  # not every WLASL clip has a packaged humanoid retarget
    rows, gaps, source_frames, meta = [], [], [], None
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
            scene = {**spec, 'links': links, 'base': {'position_m': pelvis}}
            for f in frames_two_hands(z, links):
                rows.append(measurements(f, scene))
                # The signing index and middle fingers against the base palm or fingers: index_middle_gap_m for a right-handed
                # example; for a left-handed one the same pairs with the sides exchanged. Exact for every pair (writing_gap).
                gaps.append(writing_gap(f, scene, left_handed))
    window = lambda *keys: [i for i, s in enumerate(source_frames) if any(first <= s <= last for k in keys for first, last in reading[k])]
    at_face, on_palm = window('face_contact_frames'), window('palm_contact_frames')
    stroke_frames = on_palm  # the reading's palm-contact window holds the landing and the slide
    signing = lambda r: r['left'] if left_handed else r      # measured as a right hand either way
    base = lambda r: r if left_handed else r['left']
    real = lambda v, mirrored: np.asarray(v, float) * (FLIP if mirrored else 1.)  # back to the real body frame
    shape = [bool(HANDSHAPES[c['handshape']](signing(rows[i]), c)) for i in at_face + on_palm]
    offsets = [signing(rows[i])['site_offsets'][c['contact_site']][c['contact_point']] for i in at_face]
    lo, hi = c['contact_normal_band_m']
    on_site = [lo <= o['normal_m'] <= hi and o['lateral_m'] <= c['contact_lateral_max_m'] for o in offsets]
    nearest_site = min(((o['normal_m'], o['lateral_m']) for o in offsets), key=lambda x: abs(x[0]) + x[1], default=None)
    base_flat = [bool(HANDSHAPES[c['handshape_base']](base(rows[i]), c)) for i in on_palm]
    base_normal_z = [float(base(rows[i])['palm_normal_body'][2]) for i in on_palm]
    base_ok = [flat and z >= c['base_palm_up_min'] for flat, z in zip(base_flat, base_normal_z)]
    touching = [-c['hands_penetration_max_m'] <= gaps[i] <= c['contact_max_m'] for i in on_palm]
    closest = min((gaps[i] for i in on_palm), default=None)
    landed = [i for i in on_palm if -c['hands_penetration_max_m'] <= gaps[i] <= c['contact_max_m']]
    first = stroke_frames[0] if stroke_frames else None
    tip = lambda i: real(signing(rows[i])['hand_points_body_m']['index_tip'], left_handed)
    centre = lambda i: real(base(rows[i])['palm_center_body_m'], not left_handed)
    travel, cosine, drift = 0., None, 0.
    if first is not None:
        along = real(base(rows[first])['metacarpal_body'], not left_handed)
        along = along / np.linalg.norm(along)
        along_palm = lambda i: (tip(i) - tip(first)) - (centre(i) - centre(first))  # the fingertip's travel less the base's, as the checker
        far = max(stroke_frames, key=lambda i: float(along_palm(i) @ along))
        moved = along_palm(far)
        travel = float(np.linalg.norm(moved))
        cosine = float(moved @ along) / travel if travel > 0 else None
        drift = max(float(np.linalg.norm(centre(i) - centre(first))) for i in stroke_frames)
    # As the checker: from the first frame on the palm, for as long as the fingers stay within stroke_gap_max_m of the base.
    over, k = [], landed[0] if landed else None
    while k is not None and k < len(rows) and -c['hands_penetration_max_m'] <= gaps[k] <= c['stroke_gap_max_m']:
        over.append(k)
        k += 1
    travel_over = max((float(((tip(i) - tip(over[0])) - (centre(i) - centre(over[0]))) @ along) for i in over), default=0.)
    fps = float(reading['fps'])
    transfer = (min(f for f, _ in reading['palm_contact_frames']) - max(l for _, l in reading['face_contact_frames'])) / fps
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags, what: f'retarget meets it in {frac(flags):.0%} of {what} frames' if flags else 'no packaged retarget frames'
    status = {
        'signing_hand_index_and_middle_selected': (
            'MET' if shape and frac(shape) >= MIN_FRACTION else
            f"MET_BY_SOURCE_READING (reading: {seen.get('handshape_at_face')} at the face, {seen.get('handshape')} on the palm; "
            f"{note(shape, 'contact')})" if seen.get('handshape') == 'H' and str(seen.get('handshape_at_face', '')).startswith('K') else 'NOT_MET'),
        'index_fingertip_on_the_cheek': (
            'MET' if on_site and any(on_site) else
            f"MET_BY_SOURCE_READING (reading: {seen.get('face_contact_point')} on the {seen.get('face_site')}, {seen.get('face_contact_s')} s; "
            f"retarget nearest normal and lateral offsets {nearest_site})"
            if seen.get('face_contact') and seen.get('face_contact_point') == 'index fingertip' and 'cheek' in str(seen.get('face_site')) else 'NOT_MET'),
        'base_hand_flat_palm_up': (
            'MET' if base_ok and frac(base_ok) >= MIN_FRACTION else
            f"MET_BY_SOURCE_READING (reading: base {seen.get('handshape_base')}, palm {seen.get('base_palm')}; {note(base_ok, 'palm-contact')}, "
            f"its palm normal z {[round(z, 2) for z in base_normal_z]})" if seen.get('handshape_base') in ('B', '5') and seen.get('base_palm') == 'up' else 'NOT_MET'),
        'fingers_on_the_base_palm': (
            'MET' if touching and any(touching) else
            f"MET_BY_SOURCE_READING (reading: {seen.get('palm_contact_region')}; retarget closest {closest})"
            if seen.get('palm_contact') and 'base palm' in str(seen.get('palm_contact_region')) else 'NOT_MET'),
        'stroke_toward_the_base_fingertips': (
            'MET' if travel >= c['stroke_min_m'] and cosine is not None and cosine >= c['stroke_direction_min'] else
            f"MET_BY_SOURCE_READING (reading: {seen.get('stroke')}, {seen.get('stroke_direction')}; retarget {travel:.3f} m, cosine {cosine})"
            if seen.get('stroke') == 'from_palm_heel_past_fingertips' else 'NOT_MET'),
        'fingers_stay_over_the_base_hand': (
            'MET' if travel_over >= c['stroke_min_m'] else
            f"MET_BY_SOURCE_READING (reading: the fingers slide along the palm and off past its fingertips; retarget: on the palm in "
            f"{len(landed)} of {len(on_palm)} palm-contact frames, {travel_over:.3f} m along it before its fingers are more than "
            f"{c['stroke_gap_max_m']} m from the base hand, which they are in the frames after)"
            if seen.get('stroke') == 'from_palm_heel_past_fingertips' and seen.get('palm_contact') else 'NOT_MET'),
        'base_hand_stays': ('MET' if stroke_frames and drift <= c['base_still_max_m'] else
                            f"MET_BY_SOURCE_READING (reading: base static; retarget drift {drift:.3f} m)" if seen.get('base_static') else 'NOT_MET'),
        'cheek_then_palm_within_transfer': (f"MET_BY_SOURCE_READING ({transfer:.2f} s from the last face-contact frame to the first "
                                            f"palm-contact frame)" if 0 < transfer <= c['transfer_max_s'] else 'NOT_MET'),
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'signing_hand': 'left, measured as its mirror image' if left_handed else 'right',
        'retarget': ({'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                      'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts'],
                      'face_contact_frames': len(at_face), 'palm_contact_frames': len(on_palm), 'stroke_frames': len(stroke_frames),
                      'fraction_signing_handshape': frac(shape), 'site_offsets_m': [[o['normal_m'], o['lateral_m']] for o in offsets],
                      'fraction_base_flat_palm_up': frac(base_ok), 'fraction_base_flat': frac(base_flat), 'base_palm_normal_z': base_normal_z,
                      'index_middle_gap_m': [gaps[i] for i in on_palm], 'closest_palm_contact_m': closest,
                      'stroke_m': travel, 'stroke_direction_cosine': cosine, 'base_drift_m': drift,
                      'frames_on_the_palm': len(landed), 'travel_while_over_the_base_m': travel_over}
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
