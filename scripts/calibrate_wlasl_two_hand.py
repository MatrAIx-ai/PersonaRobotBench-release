"""Independent same-gloss calibration record for a mirrored two-handed sign (MANY: both fists open into 5 hands;
WHAT variation 1: both 5 hands palm up, moving in and out together).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget with both hands, when one exists,
and a manual reading of its source frames. On the retarget frames of the reading's movement window both hands are
measured, the left one as its mirror image, as the checker measures them: the handshape, the palm direction, the
location and, for the in-and-out movement, the sideways travel and its reversals. Whatever the retarget does not
support comes from the source reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_yes_humanoid import READINGS, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, _lateral_travel, _reversals, in_location, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = {'two_hand_opening': 'opening_frames', 'two_hand_shake': 'shake_frames'}


def frames_two_hands(z, links):
    """Retarget frames with the G1 body and both hands, keyed by the scene's link paths."""
    parts = [(z['g1_link_names'].tolist(), 'g1'), (z['right_link_names'].tolist(), 'right'), (z['left_link_names'].tolist(), 'left')]
    for i, t in enumerate(z['target_times_seconds']):
        bodies = {}
        for names, key in parts:
            for j, name in enumerate(names):
                bodies[links[name]] = {'position': z[f'{key}_positions_m'][i, j].tolist(),
                                       'quaternion_wxyz': z[f'{key}_quaternions_wxyz'][i, j].tolist()}
        yield {'t': float(t), 'bodies': bodies, 'joint_positions_rad': z['joint_positions_rad'][i].tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c, family = contract['criteria'], contract.get('family')
    if family not in WINDOWS or contract.get('hands') != 'mirrored':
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
            measured = {**spec, 'links': links, 'base': {'position_m': pelvis}}
            rows = [measurements(f, measured) for f in frames_two_hands(z, links)]
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading[WINDOWS[family]])]
    hands = {'right': [rows[i] for i in window], 'left': [rows[i]['left'] for i in window]}
    seen = reading['visible']
    summary = {}

    def judged(name, test, seen_ok):
        """MET when both hands meet test in MIN_FRACTION of the window frames; otherwise the source reading decides."""
        fractions = {side: float(np.mean([bool(test(r)) for r in rs])) if rs else 0. for side, rs in hands.items()}
        summary[name] = fractions
        if window and min(fractions.values()) >= MIN_FRACTION:
            return 'MET'
        note = f"retarget meets it in {min(fractions.values()):.0%} of window frames" if window else 'no packaged retarget for this sample'
        return f'MET_BY_SOURCE_READING ({note})' if seen_ok else f'NOT_MET ({note})'

    together = 'MET_BY_SOURCE_READING' if seen.get('two_handed') and seen.get('symmetric') else 'NOT_MET'
    if family == 'two_hand_opening':
        status = {
            f"handshape_{c['handshape_start']}_then_{c['handshape_end']}": (
                'MET_BY_SOURCE_READING' if (seen.get('handshape_start'), seen.get('handshape_end')) == (c['handshape_start'], c['handshape_end'])
                else 'NOT_MET'),
            'both_hands_mirrored': together,
            'opening_speed': (f"MET_BY_SOURCE_READING (opening {seen['opening_s']} s, bound {c['opening_max_s']} s)"
                              if seen.get('opening_s', np.inf) <= c['opening_max_s'] else 'NOT_MET'),
            'openings': 'MET_BY_SOURCE_READING' if seen.get('openings', 0) >= c['openings_min'] else 'NOT_MET',
            'location_in_front': judged('location_in_front', lambda r: in_location(r, c), seen.get('height') in ('chest', 'shoulder')),
        }
    else:
        travel = {}
        for side, rs in hands.items():
            if rs:
                moved = _lateral_travel([r['palm_center_body_m'] for r in rs], c['shake_lateral_dominance_min'])
                travel[side] = {'lateral_span_m': float(np.ptp(moved)), 'reversals': _reversals(moved, c['shake_reversal_min_m']),
                                'palm_center_y_range_m': [float(min(r['palm_center_body_m'][1] for r in rs)),
                                                          float(max(r['palm_center_body_m'][1] for r in rs))]}
        summary['in_out_travel'] = travel
        met = len(travel) == 2 and all(t['lateral_span_m'] >= c['shake_amplitude_min_m'] and t['reversals'] >= c['shake_reversals_min']
                                       for t in travel.values())
        seen_ok = seen.get('movement') == 'in_out' and seen.get('reversals', 0) >= c['shake_reversals_min']
        span_note = ', '.join(f"{s} {t['lateral_span_m']:.3f} m / {t['reversals']} reversals" for s, t in travel.items()) or 'no packaged retarget'
        status = {
            f"handshape_{c['handshape']}": judged('handshape', lambda r: HANDSHAPES[c['handshape']](r, c), seen.get('handshape') == c['handshape']),
            'palms_up': judged('palms_up', lambda r: r['palm_normal_body'][2] >= c['palm_up_min'], seen.get('palms') == 'up'),
            'location_in_front': judged('location_in_front', lambda r: in_location(r, c), seen.get('height') in ('waist', 'chest')),
            'in_out_movement': ('MET' if met else f'MET_BY_SOURCE_READING (retarget: {span_note})' if seen_ok
                                else f'NOT_MET (retarget: {span_note})'),
            'both_hands_mirrored': together,
        }
    status['final_stable_hold'] = 'NOT_APPLICABLE: robot execution requirement.'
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


if __name__ == '__main__':
    main()
