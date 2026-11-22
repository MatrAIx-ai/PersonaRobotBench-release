"""Independent same-gloss calibration record for a handshape held at a body location (BEFORE, one-handed variation 0).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget, when one exists, and a manual reading
of its source frames. On the retarget frames of the reading's hold window the handshape, the place, the palm and the
thumb direction are checked with the contract's own rules; whatever the retarget does not support comes from the source
reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_yes_humanoid import READINGS, frames, sample_dir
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
    if contract.get('family') != 'location_hold':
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
        spec = build_scene(a.scene_dir / 'initial.usda')
        motion = folder / 'robot_motion.npz'
        with np.load(motion) as z:
            hand = set(z['right_link_names'].tolist())
            links = {n: ('/World/Hand/' + n if n in hand else n) for n in [*z['g1_link_names'].tolist(), *hand]}
            pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
            source_frames = z['source_frame_indices'].tolist()
            rows = [measurements(f, {**spec, 'links': links, 'base': {'position_m': pelvis}}) for f in frames(z, links)]
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['hold_frames'])]
    seen = reading['visible']
    box = c['location_box_body_m']
    tests = {
        'handshape': lambda r: HANDSHAPES[c['handshape']](r, c),
        'location': lambda r: (all(lo <= v <= hi for v, (lo, hi) in zip(r['palm_center_body_m'], (box['x'], box['y'], box['z'])))
                               and r['body_clearance_m'] <= c['near_body_max_m']),
        'palm_back': lambda r: r['palm_normal_body'][0] <= -c['palm_back_min'],
        'thumb_up': lambda r: r['hand_points_body_m']['thumb_tip'][2] - r['palm_center_body_m'][2] >= c['thumb_up_min_m'],
    }
    fractions = {k: float(np.mean([bool(t(rows[i])) for i in window])) if window else 0. for k, t in tests.items()}

    def judged(key, seen_ok, what):
        if window and fractions[key] >= MIN_FRACTION:
            return 'MET'
        note = f'retarget meets it in {fractions[key]:.0%} of hold frames' if window else 'no packaged retarget for this sample'
        return f'MET_BY_SOURCE_READING ({what}; {note})' if seen_ok else f'NOT_MET ({note})'

    hold_s = seen.get('hold_s', 0.)
    status = {
        f"handshape_{c['handshape']}": judged('handshape', seen.get('handshape') == c['handshape'], f"reading: handshape {seen.get('handshape')}"),
        'one_handed': 'MET_BY_SOURCE_READING' if seen.get('one_handed') and not seen.get('two_handed') else 'NOT_MET',
        'at_right_shoulder': judged('location', seen.get('location') == 'right_shoulder', f"reading: {seen.get('location_detail')}"),
        'palm_toward_body': judged('palm_back', str(seen.get('palm', '')).startswith('toward the body'), f"reading: palm {seen.get('palm')}"),
        'thumb_up': judged('thumb_up', str(seen.get('thumb_direction', '')).startswith('up'), f"reading: thumb {seen.get('thumb_direction')}"),
        'hold': (f"MET_BY_SOURCE_READING (held {hold_s} s, bound {c['hold_min_s']} s)" if hold_s >= c['hold_min_s'] - 1e-9
                 else f"NOT_MET (held {hold_s} s, bound {c['hold_min_s']} s)"),
        'body_contact': f"NOT_REQUIRED (reading: {seen.get('contact_body')})",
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
                      'window_frames': len(window), 'fractions': fractions}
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
