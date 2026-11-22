"""Independent same-gloss calibration record for BOOK (variation 0): two B hands opening like a book about their little-finger
edges, repeated.

Reads only the contract's calibration example: its packaged hand retarget (dual floating Sharpa hands, no body: data/v2d/
signing_first/wlasl/<sample>/retarget_clip_run01/robot_hands.npz) and a manual reading of its source frames. On every retarget
frame: the book's opening (180 degrees less the angle between the two palm normals; half of it for each hand of a symmetric
book) and the distance between the two little-finger knuckles. The left hand of the retarget is a mirror-image hand: its palm
normal from the right-hand formula points out of the back of the hand and is negated. The bounds on each hand's opening are
compared with the frames of the reading's closed and open windows; the openings are counted with the checker's own rule
(book_openings) on the frames from the first to the last frame of those windows (before them the hands rise into place,
after them they leave), on the opening alone: the retarget has no body and no collider hulls. Whatever the retarget does not
support (the handshape, the little-finger edges in contact, where the book is held) comes from the source reading. Refuses the
query and an example of another gloss, variation or form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_yes_humanoid import READINGS
from components_sign_humanoid_kinematics import hand_frame
from components_sign_humanoid_metrics import book_openings

ROOT = Path(__file__).resolve().parents[1]


def retarget_path(sample_id):
    return ROOT / f'data/v2d/signing_first/wlasl/{sample_id}/retarget_clip_run01/robot_hands.npz'


def hands(z, side, frame):
    """Link name -> position of one hand of the retarget at one frame, named as a right hand."""
    names = z[f'{side}_frame_names'].tolist()
    poses = z[f'{side}_frames_wxyz'][frame]
    return {n.replace('left_', 'right_', 1): np.asarray(poses[i][:3], float) for i, n in enumerate(names)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_book':
        raise ValueError('Use the calibration script of this contract family')
    calibration_id, query_id = contract['calibration']['sample_id'], contract['source_condition']['sample_id']
    if calibration_id == query_id:
        raise ValueError('Calibration must use an independent example, never the held-out query')
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if (reading['gloss'] != contract['source_condition']['semantic_action'] or reading['sample_id'] != calibration_id
            or reading.get('asl_lex_entry') != contract['form'] or reading['variation_id'] != contract['source_condition']['variation_id']):
        raise ValueError('Calibration reading must be the same gloss, sample, variation and form as the contract calibration example')
    seen = reading['visible']
    motion = retarget_path(calibration_id)
    rows = []
    if motion.is_file():
        with np.load(motion) as z:
            source, stamps = z['source_frame_indices'].tolist(), z['timestamps_seconds'].tolist()
            for k, s in enumerate(source):
                right, left = hand_frame(hands(z, 'right', k)), hand_frame(hands(z, 'left', k))
                n_right, n_left = right['palmar'], -left['palmar']          # the left hand is a mirror image
                book = np.pi - float(np.arccos(np.clip(n_right @ n_left, -1., 1.)))
                knuckles = float(np.linalg.norm(hands(z, 'right', k)['right_pinky_MCP_FE'] - hands(z, 'left', k)['right_pinky_MCP_FE']))
                rows.append({'source_frame': int(s), 'time_s': float(stamps[k]), 'book_opening_rad': book, 'each_hand_rad': book / 2,
                             'palm_normal_up_right': float(n_right[2]), 'palm_normal_up_left': float(n_left[2]),
                             'little_knuckles_m': knuckles})
    window = lambda key: [r for r in rows if any(first <= r['source_frame'] <= last for first, last in reading[key])]
    closed, opened = window('closed_frames'), window('open_frames')
    span = [f for pair in reading['closed_frames'] + reading['open_frames'] for f in pair]
    sign = [r for r in rows if min(span) <= r['source_frame'] <= max(span)]
    each = np.array([r['each_hand_rad'] for r in sign])
    found = (book_openings(np.array([r['time_s'] for r in sign]), each <= c['closed_max_rad'], each >= c['open_min_rad'],
                           np.ones(len(sign), bool), c) if sign else [])
    frames = lambda a, b: [sign[a]['source_frame'], sign[b - 1]['source_frame']]
    retarget_openings = [{'closed_source_frames': frames(a, b), 'open_source_frames': frames(u, w)} for a, b, u, w in found]
    frac = lambda flags: float(np.mean(flags)) if flags else 0.
    closed_ok = [r['each_hand_rad'] <= c['closed_max_rad'] for r in closed]
    open_ok = [r['each_hand_rad'] >= c['open_min_rad'] for r in opened]
    summary = lambda rs, key: [round(min(r[key] for r in rs), 4), round(max(r[key] for r in rs), 4)] if rs else None
    status = {
        'handshape': f"MET_BY_SOURCE_READING (reading: {seen.get('handshape')}; the hand-only retarget is not scored for it)"
                     if seen.get('handshape') == 'B' else 'NOT_MET',
        'closed_max_rad': (f"MET_BY_RETARGET ({frac(closed_ok):.0%} of {len(closed)} closed-window frames; each hand "
                           f"{summary(closed, 'each_hand_rad')} rad)" if closed and frac(closed_ok) >= MIN_FRACTION else
                           f"MET_BY_SOURCE_READING (reading: {seen.get('closed')}; retarget each hand {summary(closed, 'each_hand_rad')} rad)"
                           if seen.get('closed') == 'palm_to_palm' else 'NOT_MET'),
        'open_min_rad': (f"MET_BY_RETARGET ({frac(open_ok):.0%} of {len(opened)} open-window frames; each hand "
                         f"{summary(opened, 'each_hand_rad')} rad)" if opened and frac(open_ok) >= MIN_FRACTION else
                         f"MET_BY_SOURCE_READING (reading: {seen.get('open')}; retarget each hand {summary(opened, 'each_hand_rad')} rad)"
                         if seen.get('open') == 'palms_up' else 'NOT_MET'),
        'contact_max_m': (f"MET_BY_SOURCE_READING (reading: the {seen.get('edges_together')} edges together; retarget little-finger "
                          f"knuckles {summary(closed + opened, 'little_knuckles_m')} m apart, knuckle centres, not surfaces)"
                          if seen.get('edges_together') == 'little_finger' else 'NOT_MET'),
        'openings_min': (f"MET_BY_RETARGET ({len(found)} openings with the contract's opening bounds, holds and open_within_s, "
                         f"source frames {[(o['closed_source_frames'], o['open_source_frames']) for o in retarget_openings]}; "
                         f"reading: {seen.get('openings')} openings)" if len(found) >= c['openings_min'] else
                         f"MET_BY_SOURCE_READING (reading: {seen.get('openings')} openings; {len(found)} on the retarget)"
                         if seen.get('openings', 0) >= c['openings_min'] else 'NOT_MET'),
        'location_box_body_m': (f"NOT_COMPARABLE: the hand-only retarget has no body; reading: {seen.get('location')}; the G1 opens the "
                                'book at the waist (contract disclosure)'),
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': ({'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                      'kind': 'dual floating Sharpa hands (no body)', 'frames': rows,
                      'closed_window_frames': len(closed), 'open_window_frames': len(opened), 'openings': retarget_openings,
                      'fraction_closed_each_hand_within_bound': frac(closed_ok), 'fraction_open_each_hand_beyond_bound': frac(open_ok)}
                     if rows else {'available': False, 'reason': 'No packaged hand retarget for this sample; source reading only.'}),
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
