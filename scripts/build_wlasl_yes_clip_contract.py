"""Derive a per-clip YES contract from the frozen gloss contract, without changing its criteria.

The new contract keeps every criterion, skill and control of the base contract.
It replaces only the clip's identity, its same-signer support inventory (other
glosses, official training split, query excluded: the rule that reproduces the
base contract's inventory) and an independent same-gloss calibration example,
whose source-frame observation replaces the base example's sentence in the
description. It refuses a calibration example that is the query or that differs in
gloss or variation.
"""
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READINGS = ROOT / 'reports/wlasl_sign_smoke/source_readings'
MARKER = 'in the independent same-gloss example '
FULL_STOP = re.compile(r'\.(?=\s|$)')  # a sentence's full stop, not the decimal point of "0.4 s"


def replace_calibration_sentence(text, sentence):
    """Replace the base example's observation (after MARKER, up to its full stop) with this contract's observation.

    2026-11-06 fix: the first '.' was taken as the sentence end, so a duration such as "0.7 s" left ".7 s." behind
    (the committed HELP 344 and YEAR 357 texts end in "0.4 s.7 s." and "0.4 s.4 s.").
    """
    if sentence.endswith('.'):
        raise ValueError('Give the calibration sentence without its full stop (the base sentence keeps its own)')
    at = text.lower().index(MARKER)  # the sentence may start with a capital letter
    start = at + len(MARKER)
    end = FULL_STOP.search(text, start)
    if end is None:
        raise ValueError('The base example sentence has no full stop')
    return text[:start] + sentence + text[end.start():]


def sample(manifest, clip):
    index = json.loads((ROOT / 'motion_player/index.json').read_text())['samples']
    entry = next(x for x in index if x['number'] == clip)
    released = next(x for x in manifest if str(x['sample_id']) == str(entry['sample_id']))
    return entry, released


def identity(entry, released):
    return {'dataset': entry['dataset'], 'sample_id': str(entry['sample_id']), 'user_id': str(entry['user_id']),
            'semantic_action': entry['action'], 'variation_id': released['provenance']['source_record']['variation_id']}


def support(manifest, query):
    """Same signer, other glosses, official training split; never the query."""
    out = []
    for x in manifest:
        record = x['provenance']['source_record']
        if (x['user_id'] == query['user_id'] and x['action'] != query['semantic_action'] and record['split'] == 'train'
                and str(x['sample_id']) != query['sample_id']):
            out.append({'sample_id': x['sample_id'], 'semantic_action': x['action'], 'signer_id': x['user_id'],
                        'variation_id': record['variation_id'], 'split': record['split'], 'video_sha256': x['provenance']['video_sha256']})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=ROOT / 'configs/tasks/wlasl_yes_humanoid_v2.json')
    p.add_argument('--clip', type=int, required=True)
    p.add_argument('--calibration-clip', type=int, required=True)
    p.add_argument('--calibration-sentence', required=True,
                   help='Observation of the calibration example that replaces the base example sentence')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', help='Calibration record path (default: the YES v2 naming)')
    p.add_argument('--note', default=('The nod twist/deviation tolerance (0.35 rad) was set from clip 359 in the base contract; it is a '
                                      'tolerance on robot motion, not a target, and is disclosed for queries other than 358.'))
    a = p.parse_args()
    a.base = a.base.resolve()
    base_bytes = a.base.read_bytes()
    base = json.loads(base_bytes)
    manifest = json.loads((ROOT / 'manifests/wlasl.json').read_text())['samples']
    query_entry, query_released = sample(manifest, a.clip)
    cal_entry, cal_released = sample(manifest, a.calibration_clip)
    query, cal = identity(query_entry, query_released), identity(cal_entry, cal_released)
    if a.clip == a.calibration_clip or query['sample_id'] == cal['sample_id']:
        raise ValueError('The calibration example must not be the query')
    if (query['semantic_action'], query['variation_id']) != (base['source_condition']['semantic_action'], base['source_condition']['variation_id']):
        raise ValueError('Query must have the base contract gloss and variation')
    if (cal['semantic_action'], cal['variation_id']) != (query['semantic_action'], query['variation_id']):
        raise ValueError('Calibration example must share gloss and variation')
    reading = READINGS / f"{cal['sample_id']}.json"
    reading_data = json.loads(reading.read_text())
    if 'form' in base:
        # Gloss and variation do not separate citation forms (WOMAN: 5 hand or A hand at the chin).
        forms = {clip: json.loads((READINGS / f"{x['sample_id']}.json").read_text()).get('asl_lex_entry')
                 for clip, x in ((a.clip, query), (a.calibration_clip, cal)) if (READINGS / f"{x['sample_id']}.json").exists()}
        if a.calibration_clip not in forms or any(f != base['form'] for f in forms.values()):
            raise ValueError(f"Query and calibration example must use the base form {base['form']}: {forms}")
    text = replace_calibration_sentence(base['semantic_definition']['text'], a.calibration_sentence)

    c = copy.deepcopy(base)
    c['source_condition'] = query
    c['semantic_definition']['text'] = text
    c['semantic_definition']['sources'] = [s for s in base['semantic_definition']['sources'] if not s['id'].startswith('calibration_')] + [{
        'id': f"calibration_{a.calibration_clip}_source_frames", 'sample_id': cal['sample_id'], 'clip_id': a.calibration_clip,
        'signer_id': cal['user_id'], 'variation_id': cal['variation_id'], 'video_sha256': reading_data['video_sha256'],
        'use': f"Independent same-gloss, same-variation example: {a.calibration_sentence}. Not the held-out query."}]
    generic = ('clip_id', 'sample_id', 'signer_id', 'variation_id', 'report', 'interpretation')
    c['calibration'] = {**{k: v for k, v in base['calibration'].items() if k not in generic},  # family keys, e.g. palm_reading_key
                        'clip_id': a.calibration_clip, 'sample_id': cal['sample_id'], 'signer_id': cal['user_id'],
                        'variation_id': cal['variation_id'], 'report': a.report or f'reports/wlasl_sign_smoke/humanoid_v2_clip{a.clip}_calibration.json',
                        'interpretation': ('Criteria are those frozen in the base contract (calibrated there on another example); '
                                           'this record checks them against an example independent of this query.')}
    c['user_history'] = support(manifest, query)
    c['derived_from'] = {'base_contract': str(a.base.relative_to(ROOT)), 'base_sha256': hashlib.sha256(base_bytes).hexdigest(),
                         'unchanged': ['criteria', 'threshold_provenance', 'execution_contract', 'controls_required', 'scope', 'persona'],
                         'note': a.note}
    for key in [*c['derived_from']['unchanged'], *(k for k in ('family', 'hands', 'wrong_location_site', 'form', 'control_placement') if k in base)]:
        assert c[key] == base[key], key
    a.out.write_text(json.dumps(c, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({'out': str(a.out), 'query': query, 'calibration': cal, 'support_clips': len(c['user_history'])}))


if __name__ == '__main__':
    main()
