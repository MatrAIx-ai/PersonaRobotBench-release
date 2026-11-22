"""Independent same-gloss calibration record for a one-site contact with a named hand point (BED).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget, when one
exists, and a manual reading of its source frames. Handshape and palm direction are checked
on the retarget frames of the reading's contact windows; site, contact point and the number
of contacts come from the source reading, because packaged retargets do not preserve
hand-to-body distances. Refuses the query and an example of another form.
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
    if contract.get('family') != 'site_contact':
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
    window = [i for i, s in enumerate(source_frames) if any(first <= s <= last for first, last in reading['contact_frames'])]
    shape = [HANDSHAPES[c['handshape']](rows[i], c) for i in window]
    palm = [float(np.asarray(rows[i]['palm_normal_body']) @ np.asarray(c['palm_axis'])) >= c['palm_axis_min'] for i in window]
    seen = reading['visible']

    def judge(values, seen_in_reading):
        fraction = float(np.mean(values)) if values else 0.
        note = f'retarget meets it in {fraction:.0%} of contact frames' if window else 'no retarget frames in the contact window'
        if window and fraction >= MIN_FRACTION:
            return 'MET'
        return f'MET_BY_SOURCE_READING ({note})' if seen_in_reading else f'NOT_MET ({note})'

    same_site = (seen['site'], seen['contact_point']) == (c['contact_site'], c['contact_point'])
    status = {f"handshape_{c['handshape']}": judge(shape, seen.get('handshape') == c['handshape']),
              'palm_direction': judge(palm, bool(seen.get(contract['calibration']['palm_reading_key']))),
              'site_and_point': 'MET_BY_SOURCE_READING' if same_site else 'NOT_MET',
              'contact_count': 'MET_BY_SOURCE_READING' if seen.get('contacts', 0) >= c['min_contacts'] else 'NOT_MET',
              'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.'}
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
        'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'handshape_met': s, 'palm_direction_met': d,
                             'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                             'finger_pip_flexion_rad': {f: v['pip_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                             'finger_spread_rad': rows[i]['finger_spread_rad'], 'palm_normal_body': rows[i]['palm_normal_body']}
                            for i, s, d in zip(window, shape, palm)],
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
