"""Independent same-gloss calibration record for a hand circling in a location (COMPUTER, one-handed variation).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget, when one exists, and a manual
reading of its source frames. The handshape and the location are checked on the retarget frames of the reading's
movement window, and the loops are counted on the retarget palm path with the contract's own rule; whatever the
retarget does not support comes from the source reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_yes_humanoid import READINGS, frames, sample_dir
from components_sign_humanoid_metrics import HANDSHAPES, _loops, in_location, measurements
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
    if contract.get('family') != 'location_circle':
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
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['movement_frames'])]
    seen = reading['visible']
    shape = [HANDSHAPES[c['handshape']](rows[i], c) for i in window]
    placed = [in_location(rows[i], c) for i in window]
    axes = {'yz': [1, 2], 'xz': [0, 2], 'xy': [0, 1]}[c['circle_plane']]
    loops = float(_loops(np.array([rows[i]['palm_center_body_m'] for i in window])[:, axes], c['circle_radius_min_m'])) if len(window) > 2 else None
    fraction = lambda flags: float(np.mean(flags)) if flags else 0.
    note = lambda flags, what: (f'retarget meets it in {fraction(flags):.0%} of {what} frames' if window else 'no packaged retarget for this sample')
    status = {
        f"handshape_{c['handshape']}": ('MET' if window and fraction(shape) >= MIN_FRACTION
                                        else f"MET_BY_SOURCE_READING ({note(shape, 'movement')})" if seen.get('handshape') == c['handshape']
                                        else f"NOT_MET ({note(shape, 'movement')})"),
        'one_handed': 'MET_BY_SOURCE_READING' if seen.get('one_handed') else 'NOT_MET',
        'beside_head': ('MET' if window and fraction(placed) >= MIN_FRACTION
                        else f"MET_BY_SOURCE_READING ({note(placed, 'movement')})" if seen.get('beside_head') and seen.get('contact') is False
                        else f"NOT_MET ({note(placed, 'movement')})"),
        'circles_repeated': ('MET' if loops is not None and abs(loops) >= c['circles_min']
                             else (f'MET_BY_SOURCE_READING (retarget path encloses {loops:.2f} reference loops)' if loops is not None
                                   else 'MET_BY_SOURCE_READING (no packaged retarget)') if seen.get('movement') == 'circle' and seen.get('circles_min', 0) >= c['circles_min']
                             else 'NOT_MET'),
        'circle_size': ('THRESHOLD_FROM_ROBOT_STEP: one camera does not give the circle radius; circle_radius_min_m is half the move '
                        'skill\'s small step, so one four-step loop counts as more than one reference loop'),
        **({'circle_start': (f"THRESHOLD_FROM_ROBOT: loops are counted from the first {c['circle_start_still_s']} s in which the palm moves at most "
                             f"{c['circle_start_speed_max_m_s']} m/s (the final-hold speed bound); one camera does not time the signer's pause, so this is "
                             'an execution requirement, not a source reading.')} if 'circle_start_still_s' in c else {}),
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
                      'window_frames': len(window), 'reference_loops_in_window': loops}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'handshape_met': s, 'in_box': b,
                             'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                             'finger_pip_flexion_rad': {f: v['pip_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                             'finger_spread_rad': rows[i]['finger_spread_rad'], 'thumb_extension_m': rows[i]['thumb_extension_m'],
                             'palm_center_body_m': rows[i]['palm_center_body_m']}
                            for i, s, b in zip(window, shape, placed)],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
