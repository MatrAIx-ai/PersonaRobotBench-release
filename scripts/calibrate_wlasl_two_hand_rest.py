"""Independent same-gloss calibration record for a hand landing and resting on the other hand's palm (HELP, variation 0).

Reads only the contract's calibration example: a manual reading of its source frames (the released HELP clips have no packaged
retarget; the script refuses to run if one appears, so that it would be measured rather than ignored). The handshapes, the
palm-up base, the landing from above, the resting contact surfaces and the hold are checked against the contract's
thresholds. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

from calibrate_wlasl_yes_humanoid import READINGS, sample_dir

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'two_hand_rest':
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
        sample_dir(calibration_id)
        raise ValueError('A packaged retarget exists for this example: measure it before relying on the reading alone')
    except FileNotFoundError:
        pass
    seen = reading['visible']
    shapes, palms, surfaces = seen.get('handshapes', {}), seen.get('palms', {}), seen.get('contact_surfaces', {})
    met = lambda ok, note: f'MET_BY_SOURCE_READING ({note})' if ok else f'NOT_MET ({note})'
    status = {
        f"right_handshape_{c['handshape']}": met(shapes.get('right') == c['handshape'], f"reading: {shapes.get('right')}, thumb {seen.get('dominant_thumb')}"),
        f"left_handshape_{c['handshape_base']}": met(shapes.get('left') == c['handshape_base'], f"reading: {shapes.get('left')}"),
        'left_palm_up': met(palms.get('left') == 'up', f"reading: left palm {palms.get('left')}"),
        'lower_chest': met(seen.get('height') == 'lower_chest', f"reading: {seen.get('height')}"),
        'rests_little_finger_side_on_palm': met('little-finger' in surfaces.get('right', '') and 'palm' in surfaces.get('left', '')
                                                and seen.get('final_contact_hold'), f"reading: {surfaces}"),
        'landing_from_above': met(seen.get('approach_from_above'), f"reading: from {seen.get('approach_peak_height')} height, {seen.get('landings')} landing(s)"),
        'contact_hold': met(seen.get('final_hold_s', 0.) >= c['contact_hold_min_s'] - 1e-9,
                            f"held {seen.get('final_hold_s')} s, bound {c['contact_hold_min_s']} s"),
        **({'upright_fist': met(any(k in str(palms.get('right', '')) for k in ('little-finger edge down', 'little-finger side down')),
                                f"reading: right {palms.get('right')}")} if 'thumb_side_up_min' in c else {}),
        **({'rests_on_palm': met(bool(reading.get('hold_frames')) and seen.get('joint_upward_lift_in_contact') is False,
                                 f"reading: hold frames {reading.get('hold_frames')}, base motion {seen.get('base_hand_motion')}")}
           if 'rest_speed_max_m_s' in c else {}),
        'base_hand_motion': f"NOT_SCORED (reading: {seen.get('base_hand_motion')})",
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': {'available': False, 'reason': 'No packaged humanoid retarget for this sample; source reading only.'},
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
