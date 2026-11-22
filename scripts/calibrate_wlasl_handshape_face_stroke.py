"""Independent same-gloss calibration record for a face touch in a scored handshape followed by a downward stroke
(THANKSGIVING: the index of a G hand at the chin, then down to the chest).

Reads only the contract's calibration example: a manual reading of its source frames. The handshape, the touch site and
its duration, the downward movement, its length (in head heights, converted with the G1 head), its sideways part and its
end height are checked against the contract's thresholds. Refuses the query and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

from calibrate_wlasl_yes_humanoid import READINGS

ROOT = Path(__file__).resolve().parents[1]
G1_HEAD_M = .15  # chin rim (0.09 m) to crown (0.24 m) above the shoulder line on the G1 collision outline
CHEST_HEIGHTS = ('upper chest', 'mid-chest', 'chest', 'waist')  # at or below the shoulder line
DOWNWARD = ('straight_down', 'down_and_inward')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'handshape_face_stroke':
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
    drop = seen.get('travel_head_heights', 0.) * G1_HEAD_M
    site, end, sideways = str(seen.get('start_site', '')), str(seen.get('end_height', '')), seen.get('sideways_over_drop')
    allowed = 1 / c['stroke_lateral_dominance_min']
    status = {
        'one_handed': 'MET_BY_SOURCE_READING' if seen.get('one_handed') and not seen.get('two_handed') else 'NOT_MET',
        f"handshape_{c['handshape']}": ('MET_BY_SOURCE_READING' if seen.get('handshape') == c['handshape']
                                        else f"NOT_MET (reading: {seen.get('handshape')})"),
        f"touch_at_{c['contact_site']}": (f"MET_BY_SOURCE_READING (reading: {site}; {seen.get('start_contact')})" if c['contact_site'] in site
                                          else f'NOT_MET (reading: {site})'),
        'contact_min_s': (f"MET_BY_SOURCE_READING ({seen.get('contact_s')} s, bound {c['contact_min_s']} s)"
                          if seen.get('contact_s', 0.) >= c['contact_min_s'] else f"NOT_MET ({seen.get('contact_s')} s)"),
        'down_once': ('MET_BY_SOURCE_READING' if seen.get('movement') in DOWNWARD and seen.get('repetitions') == 1
                      else f"NOT_MET (reading: {seen.get('movement')}, repetitions {seen.get('repetitions')})"),
        'stroke_length': (f"MET_BY_SOURCE_READING ({seen.get('travel_head_heights')} head heights = {drop:.3f} m on the G1 head of "
                          f"{G1_HEAD_M} m, bound {c['stroke_drop_min_m']} m)" if drop >= c['stroke_drop_min_m'] - 1e-9
                          else f"NOT_MET ({drop:.3f} m, bound {c['stroke_drop_min_m']} m)"),
        'stroke_sideways': (f'MET_BY_SOURCE_READING (sideways {sideways} of the drop, at most {allowed:.2f})'
                            if sideways is not None and sideways <= allowed + 1e-9 else f'NOT_MET (sideways {sideways} of the drop, at most {allowed:.2f})'),
        'stroke_end_height': (f'MET_BY_SOURCE_READING (reading: ends at the {end})' if any(end.startswith(h) for h in CHEST_HEIGHTS)
                              else f'NOT_MET (reading: ends at {end})'),
        'stroke_max_s': 'EXECUTION_BOUND: the examples take about 0.1 s; the bound allows the robot skills their time.',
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
