"""Independent same-gloss calibration record for a face touch followed by a downward stroke (THIN, one-handed variation 1).

Reads only the contract's calibration example: a manual reading of its source frames (the variation-1 clips have no
packaged retarget; the script refuses to run if one appears, so that it would be measured rather than ignored). The touch
site, the straight downward stroke, its length (in head heights, converted with the G1 head) and its end height are checked
against the contract's thresholds. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

from calibrate_wlasl_yes_humanoid import READINGS, sample_dir

ROOT = Path(__file__).resolve().parents[1]
G1_HEAD_M = .15  # chin rim (0.09 m) to crown (0.24 m) above the shoulder line on the G1 collision outline
END_HEIGHTS = ('base of the neck', 'upper chest', 'mid-chest', 'chest', 'waist')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'face_stroke':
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
    drop = seen.get('travel_head_heights', 0.) * G1_HEAD_M
    site = str(seen.get('start_site', ''))
    end = str(seen.get('end_height', ''))
    status = {
        'one_handed': 'MET_BY_SOURCE_READING' if seen.get('one_handed') and not seen.get('two_handed') else 'NOT_MET',
        f"touch_at_{c['contact_site']}": (f"MET_BY_SOURCE_READING (reading: {site}; {seen.get('start_contact')})" if c['contact_site'] in site
                                          else f'NOT_MET (reading: {site})'),
        'straight_down_once': ('MET_BY_SOURCE_READING' if seen.get('movement') == 'straight_down' and seen.get('repetitions') == 1
                               else f"NOT_MET (reading: {seen.get('movement')}, repetitions {seen.get('repetitions')})"),
        'stroke_length': (f"MET_BY_SOURCE_READING ({seen.get('travel_head_heights')} head heights = {drop:.3f} m on the G1 head of "
                          f"{G1_HEAD_M} m, bound {c['stroke_drop_min_m']} m)" if drop >= c['stroke_drop_min_m'] - 1e-9
                          else f"NOT_MET ({drop:.3f} m, bound {c['stroke_drop_min_m']} m)"),
        'stroke_end_height': (f'MET_BY_SOURCE_READING (reading: ends at the {end})' if any(end.startswith(h) for h in END_HEIGHTS)
                              else f'NOT_MET (reading: ends at {end})'),
        'handshape': f"NOT_SCORED (reading: {seen.get('handshape', seen.get('handshape_start'))}; the four examples differ)",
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
