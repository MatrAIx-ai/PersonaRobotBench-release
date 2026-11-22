"""Independent same-gloss calibration record for a two-site thumb-contact sequence contract (WOMAN).

Reads only the contract's calibration example: its packaged G1+Sharpa retarget and
a manual reading of its source frames. Each step's handshape is checked on the
retarget frames of that step's contact window; sites, order and the contacting
point come from the source reading, because packaged retargets do not preserve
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
    if contract.get('family') != 'thumb_contact_sequence':
        raise ValueError('Use calibrate_wlasl_contact.py for one-site contact contracts')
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
    seen = reading['visible']
    steps, per_step, status = c['sequence'], [], {}
    observed = [[r['site'], r['handshape']] for r in reading['sequence']]
    accepted = [[[s['site'], s['handshape']] for s in steps]]
    if c.get('sequence_any_order'):
        accepted.append(accepted[0][::-1])
    # An example in the other accepted order is checked step by step after reversing it.
    reads = reading['sequence'][::-1] if observed == accepted[-1] and observed != accepted[0] else reading['sequence']
    for k, (step, read) in enumerate(zip(steps, reads)):
        if (read['site'], read['handshape']) != (step['site'], step['handshape']):
            raise ValueError(f'Reading step {k} differs from the contract sequence')
        first, last = read['contact_frames']
        window = [i for i, s in enumerate(source_frames) if first <= s <= last]
        shape = [HANDSHAPES[step['handshape']](rows[i], c) for i in window]
        fraction = float(np.mean(shape)) if shape else 0.
        note = f'retarget meets it in {fraction:.0%} of contact frames' if window else 'no retarget frames in the contact window'
        key = f"step{k + 1}_{step['site']}_handshape_{step['handshape']}"
        status[key] = 'MET' if window and fraction >= MIN_FRACTION else f'MET_BY_SOURCE_READING ({note})'
        per_step.append({'site': step['site'], 'handshape': step['handshape'], 'source_contact_frames': read['contact_frames'],
                         'retarget_frames': [{'frame': i, 'source_frame': source_frames[i], 'handshape_met': s,
                                              'finger_palmar_flexion_rad': {f: v['mcp_palmar_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                                              'finger_pip_flexion_rad': {f: v['pip_flexion_rad'] for f, v in rows[i]['fingers'].items()},
                                              'finger_spread_rad': rows[i]['finger_spread_rad'], 'thumb_extension_m': rows[i]['thumb_extension_m'],
                                              'thumb_cross_m': rows[i]['thumb']['cross_m'], 'palm_normal_body': rows[i]['palm_normal_body']}
                                             for i, s in zip(window, shape)]})
    order_ok = observed in accepted and seen.get('sequence') == observed and seen.get('contact_point') == c['contact_point']
    status['sites_order_and_point'] = 'MET_BY_SOURCE_READING' if order_ok else 'NOT_MET'
    status['palm_direction'] = 'NOT_REQUIRED' if c['palm_axis_min'] <= -1 else 'NOT_VERIFIABLE'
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
        'steps': per_step,
        'criteria_status': status,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(record, stream, indent=1)
        stream.write('\n')
    print(json.dumps(record['criteria_status'], indent=1))


if __name__ == '__main__':
    main()
