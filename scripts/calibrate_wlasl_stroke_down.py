"""Independent same-gloss calibration record for a handshape drawn straight down in front of the body's midline
(THIN, the one-handed form of clip 351).

Reads only the contract's calibration example: a manual reading of its source frames (the example is an instance of the
WLASL release outside this benchmark and has no packaged retarget). One hand, the midline, the straight stroke down, its
length (in head heights, converted with the G1 head) and the hold at the end are checked against the reading; the
handshape against ASL-LEX and the reading. Refuses the query, its signer and an example of another form.
"""
import argparse
import hashlib
import json
from pathlib import Path

from calibrate_wlasl_yes_humanoid import READINGS

ROOT = Path(__file__).resolve().parents[1]
G1_HEAD_M = .15  # chin rim (0.09 m) to crown (0.24 m) above the shoulder line on the G1 collision outline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    contract = json.loads(a.contract.read_text())
    c = contract['criteria']
    if contract.get('family') != 'neutral_stroke_down':
        raise ValueError('Use the calibration script of this contract family')
    calibration_id, query = contract['calibration']['sample_id'], contract['source_condition']
    reading_path = READINGS / f'{calibration_id}.json'
    reading = json.loads(reading_path.read_text())
    if calibration_id == query['sample_id'] or reading['signer_id'] == query['user_id']:
        raise ValueError('Calibration must use an independent example of another signer, never the held-out query')
    if (reading['gloss'] != query['semantic_action'] or reading['sample_id'] != calibration_id or reading['variation_id'] != query['variation_id']
            or reading.get('asl_lex_entry') != contract['form']):
        raise ValueError('Calibration reading must be the same gloss, variation, sample and form as the contract calibration example')
    seen = reading['visible']
    lex = next(s for s in contract['semantic_definition']['sources'] if s['id'] == 'asl_lex_2_0')['entry']
    drop = seen.get('travel_head_heights', 0.) * G1_HEAD_M
    sideways = seen.get('sideways_px', 0) / max(seen.get('travel_px', 0), 1)
    status = {
        'one_hand': f"MET_BY_SOURCE_READING (reading: {seen.get('nondominant')})" if seen.get('one_handed') and not seen.get('two_handed') else 'NOT_MET',
        'handshape_I': (f"MET_BY_ASL_LEX_CODING_ONLY (ASL-LEX {lex['EntryID']}: handshape {lex['Handshape.2.0']}, thumb {lex['ThumbPosition.2.0']}; "
                        f"reading: {seen.get('handshape')}, little finger {seen.get('little_finger')}: the example neither shows nor contradicts it)"
                        if c['handshape'] == 'I' and lex['Handshape.2.0'] == 'i' and seen.get('handshape') == 'closed hand'
                        and seen.get('little_finger') == 'not visible' else 'NOT_MET'),
        'on_the_midline': (f"MET_BY_SOURCE_READING (reading: {seen.get('start_site')} to {seen.get('end_site')}, {seen.get('sideways_px')} px sideways)"
                           if seen.get('on_midline') else 'NOT_MET'),
        'stroke_length': (f"MET_BY_SOURCE_READING ({seen.get('travel_head_heights')} head heights = {drop:.3f} m on the G1 head of "
                          f"{G1_HEAD_M} m, bound {c['stroke_drop_min_m']} m)" if drop >= c['stroke_drop_min_m'] - 1e-9 else 'NOT_MET'),
        'straight_down': (f"MET_BY_SOURCE_READING (reading: {seen.get('movement')}, sideways {sideways:.2f} of the drop, bound "
                          f"{1 / c['stroke_vertical_dominance_min']:.2f}; the forward part is not visible in the frontal view)"
                          if seen.get('movement') == 'straight_down' and sideways * c['stroke_vertical_dominance_min'] <= 1. else 'NOT_MET'),
        'held_before_the_stroke': (f"MET_BY_SOURCE_READING (reading: held {seen.get('start_hold_s')} s)"
                                   if seen.get('start_hold_s', 0.) >= c['start_min_s'] else 'NOT_MET'),
        'ends_lowered': (f"MET_BY_SOURCE_READING (reading: held at the end {seen.get('final_hold_s')} s, one movement)"
                         if seen.get('final_hold_s', 0.) >= c['final_hold_s'] - 1e-9 and seen.get('repetitions') == 1 else 'NOT_MET'),
        'start_and_end_heights': f"NOT_SCORED (reading: {seen.get('start_site')} to {seen.get('end_site')})",
        'palm_direction': f"NOT_SCORED (reading: {seen.get('palm')})",
        'body_contact': f"NOT_SCORED (reading: start {seen.get('start_contact')}, end {seen.get('end_contact')})",
        'final_stable_hold': 'NOT_APPLICABLE: robot execution requirement.',
    }
    record = {
        'scope': 'Independent same-gloss calibration record; not a semantic or persona validation',
        'contract_version': contract['version'], 'contract_sha256': hashlib.sha256(a.contract.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'query_sample_id': query['sample_id'], 'heldout_query_read': 'Not for this record. The query was read on 2026-11-07 (round 2) to learn its form; see the contract\'s design_exposure.',
        'calibration_sample': {k: reading[k] for k in ('sample_id', 'signer_id', 'gloss', 'variation_id', 'asl_lex_entry')},
        'retarget': {'available': False, 'reason': 'An instance of the WLASL release outside this benchmark: no packaged humanoid retarget; source reading only.'},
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
