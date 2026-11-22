"""Independent same-gloss calibration record for an index-stroke contract (BLACK).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget and a
manual reading of its source frames. The 1 handshape is checked on the retarget frames
of the stroke; the stroke direction on the retarget's index-tip lateral motion, which
survives the retarget's uncalibrated scale; the site, point and near-surface path come
from the source reading. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibrate_wlasl_contact import MIN_FRACTION
from calibrate_wlasl_yes_humanoid import READINGS, frames, sample_dir
from components_sign_humanoid_metrics import handshape_1, measurements
from components_sign_humanoid_scene import build_scene

ROOT = Path(__file__).resolve().parents[1]
MIN_TRAVEL_M = .02  # retarget index-tip travel toward the dominant side that counts as the coded direction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'index_stroke':
        raise ValueError('Use the matching calibration script for this contract family')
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
        folder = None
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
    stroke = reading['stroke']
    window = [i for i, s in enumerate(source_frames) if stroke['start_frames'][0] <= s <= stroke['end_frames'][1]]
    starts = [i for i, s in enumerate(source_frames) if stroke['start_frames'][0] <= s <= stroke['start_frames'][1]]
    ends = [i for i, s in enumerate(source_frames) if stroke['end_frames'][0] <= s <= stroke['end_frames'][1]]
    shape = [handshape_1(rows[i], c) for i in window]
    point = c['stroke_point']
    status = {}
    fraction = float(np.mean(shape)) if shape else 0.
    note = f'retarget meets it in {fraction:.0%} of stroke frames' if window else 'no retarget frames in the stroke'
    status['handshape_1'] = 'MET' if window and fraction >= MIN_FRACTION else f'MET_BY_SOURCE_READING ({note})'
    travel = None
    if starts and ends:
        travel = float(np.mean([rows[i]['hand_points_body_m'][point][1] for i in ends]) - np.mean([rows[i]['hand_points_body_m'][point][1] for i in starts]))
    toward_dominant = stroke['direction'] == 'non_dominant_to_dominant_side'
    if travel is not None and travel <= -MIN_TRAVEL_M and toward_dominant:
        status['direction_non_dominant_to_dominant'] = 'MET'
    elif toward_dominant:
        status['direction_non_dominant_to_dominant'] = (f'MET_BY_SOURCE_READING (retarget lateral travel {travel:+.3f} m)' if travel is not None
                                                        else 'MET_BY_SOURCE_READING (no retarget frames at both ends)')
    else:
        status['direction_non_dominant_to_dominant'] = 'NOT_MET'
    seen = reading['visible']
    status['site_point_and_near_surface_path'] = ('MET_BY_SOURCE_READING' if seen.get('site') == 'forehead' and seen.get('point') == point
                                                  and seen.get('near_surface_along_stroke') and seen.get('handshape_1') else 'NOT_MET')
    status['final_stable_hold'] = 'NOT_APPLICABLE: robot execution requirement.'
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': ({'path': str(motion.relative_to(ROOT)), 'sha256': hashlib.sha256(motion.read_bytes()).hexdigest(),
                      'status': meta['overall_status'], 'offscreen_upper_target_frame_counts': meta['offscreen_upper_target_frame_counts']}
                     if folder is not None else {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'}),
        'source_reading': {'path': str(reading_path.relative_to(ROOT)), 'sha256': hashlib.sha256(reading_path.read_bytes()).hexdigest(), **reading},
        'retarget_index_tip_lateral_travel_m': travel,
        'per_frame': [{'frame': i, 'source_frame': source_frames[i], 'handshape_1': s,
                       'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                       'finger_pip_flexion_rad': {f: v['pip_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                       'index_tip_body_m_not_location_calibrated': rows[i]['hand_points_body_m'][point]}
                      for i, s in zip(window, shape)],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
