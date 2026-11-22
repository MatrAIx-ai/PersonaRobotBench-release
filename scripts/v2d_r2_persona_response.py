"""Does the robot's motion follow the user proportions the model was told?

Ratios are comparable only within one sign, because each is relative to that sign's neutral control. So
this compares pairs of clips of the same sign and feature with different stated ratios, and counts how
often the larger stated ratio gave the larger measured ratio. It also lists model rationales that cite the
user's proportions. Clips from one user share a stated ratio, so pairs are not independent and no p-value
is reported. Reads saved files only.
"""
import argparse
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from v2d_persona_contract import LABEL
from v2d_r2_report import REPORTS, latest_rows, read

NAMES = {text: feature for feature, text in LABEL.items()}
CITES_USER = re.compile(r'\b(user|signer|proportion|persona)\b', re.I)


def stated(context):
    return {NAMES[line['feature']]: line['ratio_to_other_signers_median'] for line in context.get('measured_support_summary', []) if line['feature'] in NAMES}


def measurements(rows):
    found = []
    for row in rows.values():
        folder = row['attempt_dir']
        told = stated(read(folder / 'persona/public_context.json'))
        for check in read(folder / 'persona/score.json').get('checks', []):
            if 'ratio' in check and check['feature'] in told:
                found.append(dict(clip_id=row['clip_id'], sign=row.get('class_key'), feature=check['feature'], told=told[check['feature']], made=round(check['ratio'], 3)))
    return found


def direction(found):
    """Same-sign, same-feature clip pairs with different stated ratios, counted by whether the motion followed."""
    groups = defaultdict(list)
    for item in found:
        groups[item['sign'], item['feature']].append(item)
    table = {}
    for (sign, feature), items in sorted(groups.items()):
        counts = dict(followed=0, opposed=0, tied=0)
        for a, b in combinations(items, 2):
            if a['told'] != b['told']:
                gap = (a['told'] - b['told']) * (a['made'] - b['made'])
                counts['followed' if gap > 0 else 'opposed' if gap < 0 else 'tied'] += 1
        if sum(counts.values()):
            table[f'{sign} {feature}'] = counts
    return table


def citations(rows):
    found = []
    for row in rows.values():
        for path in sorted((row['attempt_dir'] / 'run/job/inference').glob('*/response.json')):
            text = str(read(path).get('rationale') or '')
            if CITES_USER.search(text):
                found.append(dict(clip_id=row['clip_id'], rationale=text[:300]))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=REPORTS / 'persona_response_20261106.json')
    a = p.parse_args()
    rows = latest_rows()
    with_summary = [r for r in rows.values() if read(r['attempt_dir'] / 'persona/public_context.json').get('measured_support_summary')]
    found = measurements(rows)
    table = direction(found)
    total = {k: sum(v[k] for v in table.values()) for k in ('followed', 'opposed', 'tied')}
    result = dict(scope='Same-sign clip pairs with different stated ratios. Pairs share users and are not independent, so this is descriptive.', clips_with_stated_ratios=len(with_summary), clips_with_measured_ratio=len({m['clip_id'] for m in found}), pairs=total, by_sign_feature=table, rationales_citing_the_user=citations(rows), measurements=found)
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != 'measurements'}, indent=1)[:1900])


if __name__ == '__main__':
    main()
