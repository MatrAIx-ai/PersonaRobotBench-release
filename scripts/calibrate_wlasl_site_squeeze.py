"""Independent same-gloss calibration record for a fist held against the mouth and squeezing (ORANGE).

Reads only the contract's calibration example: a manual reading of its source frames. The place, the contact, the side of
the hand toward the face, the number of closures and their durations are checked against the contract; the contract's
distances and angles follow the G1 head and hand and are listed as such. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

from calibrate_wlasl_yes_humanoid import READINGS

ROOT = Path(__file__).resolve().parents[1]
LOWER_FACE = ('mouth', 'lips', 'chin')  # what the zone around the G1 mouth site covers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'site_squeeze':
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
    site = str(seen.get('start_site', ''))
    met = lambda ok, note='': ('MET_BY_SOURCE_READING' if ok else 'NOT_MET') + (f' ({note})' if note else '')
    status = {
        'one_handed': met(seen.get('one_handed') and not seen.get('two_handed')),
        f"at_the_{c['near_site']}": met(any(word in site for word in LOWER_FACE), f'reading: {site}'),
        'contact': met(seen.get('contact') is True),
        'thumb_side_toward_face': met(seen.get('thumb_side_toward_face') is True, f"reading: palm {seen.get('palm')}"),
        'near_min_s': met(seen.get('contact_s', 0.) >= c['near_min_s'], f"{seen.get('contact_s')} s at the face, bound {c['near_min_s']} s"),
        'min_closures': met(seen.get('closures', 0) >= c['min_closures'] and seen.get('opening_between') is True,
                            f"{seen.get('closures')} closures with an opening between"),
        'closed_min_s': met(seen.get('closed_s_min', 0.) >= c['closed_min_s'], f"shortest closure {seen.get('closed_s_min')} s, bound {c['closed_min_s']} s"),
        'open_min_s': met(seen.get('opened_s', 0.) >= c['open_min_s'], f"opening {seen.get('opened_s')} s, bound {c['open_min_s']} s"),
        'no_path_movement': met(seen.get('path_movement') == 'none'),
        'thumb': f"NOT_SCORED (reading: {seen.get('thumb')}; an open robot thumb would enter the head at this pose)",
        'finger_open_max_rad, near_normal_max_m, near_lateral_max_m, thumb_axis_min, contact_max_m': (
            'THRESHOLDS_FROM_ROBOT_GEOMETRY: one camera gives neither joint angles nor 3D distances; the bounds follow the G1 head '
            '(mouth and chin sites 2 cm apart), the size of the fist and the half fold of the robot fingers'),
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query_id, 'heldout_query_read': False,
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': {'used': False, 'reason': 'The record relies on the source reading; a packaged retarget, where one exists, is not measured.'},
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
