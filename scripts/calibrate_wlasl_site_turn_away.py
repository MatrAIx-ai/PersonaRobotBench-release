"""Independent same-gloss calibration record for a hand held at the mouth and turned away from the face (HOT).

Reads only the contract's calibration example: a manual reading of its source frames and, when one exists, its
packaged G1+Sharpa retarget for the handshape. One camera gives neither the distance from the mouth nor the palm
angle in 3D, so the place, the palm direction, the turn and the movement away come from the reading; the contract's
distances and angles follow the G1 head and arm and are listed as such. Refuses the query and an example of another form.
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
READ_HANDSHAPES = {'C5': 'curved_5'}  # contract handshape -> the reading's word for it
AWAY_PALMS = ('forward', 'down', 'down_or_forward', 'sideways')
HEAD_WIDTH_M = .15  # adult head breadth, to compare a distance read in head widths with away_min_m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--scene-dir', type=Path, required=True, help='New folder for the scene; used only when the example has a retarget')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'site_turn_away':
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
        spec = build_scene(a.scene_dir / 'initial.usda', face_visor=contract.get('scene', {}).get('face_visor'))
        motion = folder / 'robot_motion.npz'
        with np.load(motion) as z:
            hand = set(z['right_link_names'].tolist())
            links = {n: ('/World/Hand/' + n if n in hand else n) for n in [*z['g1_link_names'].tolist(), *hand]}
            pelvis = z['g1_positions_m'][0, z['g1_link_names'].tolist().index('pelvis')].tolist()
            source_frames = z['source_frame_indices'].tolist()
            rows = [measurements(f, {**spec, 'links': links, 'base': {'position_m': pelvis}}) for f in frames(z, links)]
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['start_frames'])]
    shape = [HANDSHAPES[c['handshape']](rows[i], c) for i in window]
    seen = reading['visible']
    fraction = float(np.mean(shape)) if shape else 0.
    note = f'retarget meets it in {fraction:.0%} of the frames at the mouth' if window else 'no packaged retarget for this sample'
    met = lambda ok: 'MET_BY_SOURCE_READING' if ok else 'NOT_MET'
    status = {
        f"handshape_{c['handshape']}": ('MET' if window and fraction >= MIN_FRACTION
                                        else f'MET_BY_SOURCE_READING ({note})' if seen.get('handshape') == READ_HANDSHAPES[c['handshape']]
                                        else f'NOT_MET ({note})'),
        'one_handed': met(seen.get('one_handed') is True),
        f"at_the_{c['near_site']}": met(seen.get(f"at_{c['near_site']}") is True),
        'palm_toward_face_there': met(seen.get('palm_toward_face_at_start') is True),
        'near_min_s': met(seen.get('at_mouth_s', 0.) >= c['near_min_s']),
        'palm_turned_away': met(seen.get('movement') == 'turn_and_move_away' and seen.get('end_palm') in AWAY_PALMS),
        'away_min_m': met(seen.get('away_head_widths', 0.) * HEAD_WIDTH_M >= c['away_min_m']),
        'turn_away_max_s': met(0. < seen.get('turn_away_s', 0.) <= c['turn_away_max_s']),
        'contact': ('CONSISTENT: the reading sees no pressing contact; the contract neither requires nor excludes contact'
                    if seen.get('contact') is False else 'NOT_MET: the example presses on the face, which the contract does not score'),
        'near_normal_max_m, near_lateral_max_m, palm_axis_min, away_palm_axis_max': (
            'THRESHOLDS_FROM_ROBOT_GEOMETRY: one camera gives neither the 3D distance from the mouth nor the palm angle; the bounds '
            'follow the G1 head (chin, mouth and nose sites 2 and 3 cm apart) and the palm directions the arm reaches there'),
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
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
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'handshape_met': s,
                             'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                             'finger_pip_flexion_rad': {f: v['pip_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                             'finger_spread_rad': rows[i]['finger_spread_rad'], 'thumb_extension_m': rows[i]['thumb_extension_m'],
                             'palm_center_body_m': rows[i]['palm_center_body_m'], 'palm_normal_body': rows[i]['palm_normal_body'],
                             'site_offset_m': rows[i]['site_offsets'][c['near_site']][c['near_point']]}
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
