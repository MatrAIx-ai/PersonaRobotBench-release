"""Write the WLASL summary per claimed batch (B14, B04): per clip, the first valid and the latest Astra attempt, the checker
family, and how independent the calibration example is (reads stored records and contracts only; never rescores). A run that
scripts/tools/rescore_two_hand.py re-scored after a checker correction shows its re-scored outcome from that record.

usage (from the worktree root): python -I scripts/tools/wlasl_summary.py reports/wlasl_sign_smoke/b14_wlasl_summary.md
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

W = Path('outputs/wlasl_team')
RESCORED = Path('reports/wlasl_sign_smoke/rescored_two_hand_runs.json')  # written by scripts/tools/rescore_two_hand.py
# The WLASL clips of the claimed batches (the claim board, 2026-10-18; B04 claimed 2026-10-20).
B14 = {358, 359, 370, 341, 342, 382, 383, 384, 385, 360, 361, 336, 338, 340, 331, 332, 333, 334, 386, 387, 388, 389, 390, 391, 392,
       362, 363, 369, 379, 380, 381, 374, 375, 366, 372, 373, 376, 377, 345, 346, 354, 355, 395, 398, 399, 400}
B04 = {302, 310, 313, 317, 319, 320, 321, 322, 324, 328, 329, 335, 337, 339, 343, 344, 347, 348, 349, 350, 351, 352, 353, 356, 357, 364}
BATCHES = {'B14': B14, 'B04': B04}
# Whether the coding agent viewed source frames of the query clip while designing its contract (each contract's
# design_exposure field; the YES v2 contracts predate that field).
QUERY_VIEWED = {'wlasl_yes_humanoid_v2.json': None, 'wlasl_yes_humanoid_v2_clip359.json': None,
                'wlasl_mother_humanoid_v1.json': True, 'wlasl_fine_humanoid_v1.json': True, 'wlasl_fine_humanoid_v1_clip342.json': True,
                'wlasl_woman5_humanoid_v1.json': True, 'wlasl_woman5_humanoid_v1_clip383.json': True,
                'wlasl_womana_humanoid_v1.json': True, 'wlasl_womana_humanoid_v1_clip385.json': True,
                'wlasl_black_humanoid_v1.json': True, 'wlasl_black_humanoid_v1_clip361.json': True,
                'wlasl_deaf_humanoid_v1.json': True, 'wlasl_deaf_humanoid_v1_clip336.json': True, 'wlasl_deaf_humanoid_v1_clip338.json': False,
                'wlasl_candy1_humanoid_v1.json': False, 'wlasl_candy2_humanoid_v1.json': True,
                'wlasl_candy2_humanoid_v1_clip332.json': False, 'wlasl_candy2_humanoid_v1_clip333.json': True,
                'wlasl_bed_humanoid_v1.json': True, 'wlasl_bed_humanoid_v1_clip388.json': True,
                'wlasl_bowling_humanoid_v1.json': False, 'wlasl_bowling_humanoid_v1_clip391.json': False, 'wlasl_bowling_humanoid_v1_clip392.json': False,
                'wlasl_finish_humanoid_v1.json': True, 'wlasl_finish_humanoid_v1_clip363.json': True,
                'wlasl_many_humanoid_v1.json': False, 'wlasl_what_humanoid_v1.json': True, 'wlasl_what_humanoid_v1_clip381.json': True,
                'wlasl_candy1_humanoid_v1_clip335.json': True, 'wlasl_deaf_humanoid_v1_clip337.json': True,
                'wlasl_deaf_humanoid_v1_clip339.json': True, 'wlasl_who_humanoid_v1.json': True, 'wlasl_who_humanoid_v1_clip329.json': True,
                'wlasl_computer_humanoid_v1.json': True, 'wlasl_computer_humanoid_v1_clip320.json': True,
                'wlasl_computer_humanoid_v2.json': True, 'wlasl_computer_humanoid_v2_clip320.json': True,
                **{f'wlasl_{name}.json': True for name in (
                    'before_humanoid_v1', 'before_humanoid_v1_clip322', 'thin_humanoid_v1', 'thin_humanoid_v1_clip348',
                    'thin_humanoid_v1_clip349', 'thin_humanoid_v1_clip350', 'computer_humanoid_v3', 'help_humanoid_v3',
                    'help_humanoid_v3_clip344', 'year_humanoid_v1', 'year_humanoid_v1_clip357', 'before2_humanoid_v1',
                    'computer_forearm_humanoid_v1', 'walk_humanoid_v1', 'walk_humanoid_v1_clip353')}}
RUN = re.compile(r'^(\d{3})([a-z0-9]+)_astra_(described|gloss)_(\d\d)$')


def read(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def main():
    invalid = {e['job'].split('/')[-1] for e in (read(W / 'INVALID_USAGE_LIMIT.json') or {'episodes': []})['episodes']}
    rescored = {r['run']: r for r in (read(RESCORED) or {'changed': []})['changed']}
    runs = {}
    for d in sorted(W.iterdir()):
        m = RUN.match(d.name)
        v = read(d / 'episode/verification.json') if m else None
        if not v:
            continue
        clip, mode, attempt = int(m.group(1)), m.group(3), m.group(4)
        audit = (read(d / 'full_inference_audit.json') or {}).get('status', '-')
        outcome = (f"{rescored[d.name]['rescored']} (re-scored; recorded {rescored[d.name]['recorded']})" if d.name in rescored
                   else v['task_outcome'])
        runs.setdefault((clip, mode), []).append({'name': d.name, 'attempt': attempt, 'outcome': outcome, 'audit': audit,
                                                   'invalid': d.name in invalid, 'contract': Path(v['parameters']['contract']).name})
    rows, cross, same_signer, outside = [], [], [], []
    for (clip, mode), attempts in sorted(runs.items()):
        valid = [a for a in attempts if not a['invalid']]
        first, last = (valid[0], valid[-1]) if valid else (None, None)
        c = read(Path('configs/tasks') / attempts[-1]['contract']) or {}
        cal = c.get('calibration', {})
        cal_clip, cal_signer, q_signer = cal.get('clip_id'), str(cal.get('signer_id')), str(c.get('source_condition', {}).get('user_id'))
        batch = next((b for b, ids in BATCHES.items() if clip in ids), '?')
        in_b14, same = any(cal_clip in ids for ids in BATCHES.values()), cal_signer == q_signer
        (cross if in_b14 else outside).append(clip)
        if same:
            same_signer.append(clip)
        viewed = QUERY_VIEWED.get(attempts[-1]['contract'])
        rows.append({'clip': clip, 'batch': batch, 'mode': mode, 'gloss': c.get('form', '?'), 'family': c.get('family', 'wrist_nod'),
                     'first': first['outcome'] if first else '-', 'last': last['outcome'] if last else '-', 'attempts': len(attempts),
                     'invalid': sum(a['invalid'] for a in attempts), 'audit': last['audit'] if last else '-',
                     'cal': f"{cal_clip} (signer {cal_signer}{', a claimed query' if in_b14 else ', outside the claimed batches'}{', same signer' if same else ''})",
                     'viewed': {True: 'yes', False: 'no', None: 'not recorded'}[viewed]})
    keys = ['clip', 'gloss', 'family', 'first', 'last', 'attempts', 'invalid', 'audit', 'cal', 'viewed']
    head = ['clip', 'form', 'checker family', 'first valid attempt', 'latest attempt', 'attempts', 'invalid (usage limit)',
            'audit of the latest', 'calibration example', 'query frames viewed']
    text = ['# WLASL sign clips by claimed batch: attempts and calibration independence', '',
            'Generated by `scripts/tools/wlasl_summary.py` from the run folders and the current contracts. Outcomes are as recorded, '
            'except runs re-scored after a checker correction (`rescored_two_hand_runs.json`, written by '
            '`scripts/tools/rescore_two_hand.py`), marked "re-scored". '
            'An attempt is invalid when the Codex usage limit interrupted it (neither success nor failure). "First valid attempt" is the '
            'first attempt not so interrupted; "latest attempt" is the most recent one. Interface repairs between attempts never changed '
            'a threshold. Source persona is N/A throughout, and every row is a single trial, not a rate.', '',
            'Description-assisted instruction, per batch:', '']
    for batch, ids in BATCHES.items():
        described = [r for r in rows if r['mode'] == 'described' and r['batch'] == batch]
        if not described:
            continue
        first_pass = sum(r['first'].startswith('PASS') for r in described)
        last_pass = sum(r['last'].startswith('PASS') for r in described)
        families = Counter(r['family'] for r in described)
        text += [f'## {batch}', '',
                 f'**{len(described)} of the {len(ids)} {batch} WLASL clips attempted; {first_pass} PASS on the first valid attempt; '
                 f'{last_pass} PASS on the latest attempt.** ' + f"Families: {', '.join(f'{k} {n}' for k, n in sorted(families.items()))}.", '',
                 '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
        text += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in described]
        text.append('')
    gloss_only = [r for r in rows if r['mode'] == 'gloss']
    if gloss_only:
        text += ['', f"**Gloss-only instruction (ablation): {len(gloss_only)} clips; {sum(r['last'].startswith('PASS') for r in gloss_only)} PASS.** Design, controls and the failure analysis: [gloss_only_ablation_v1.md](gloss_only_ablation_v1.md).", '',
                 '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
        text += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in gloss_only]
    text += ['', '## Calibration independence', '',
             f"- Calibrated on an example outside the claimed batches (independent of every query): {sorted(set(outside))}.",
             f"- Calibrated on another claimed clip of the same gloss (the example is itself a query, so its frames were viewed): {sorted(set(cross))}. "
             'The released WLASL manifest holds no further example of these glosses, so no independent example exists for them.',
             f"- Calibration example by the same signer as the query: {sorted(set(same_signer))}.",
             '- Thresholds never came from a query clip; the design_exposure field of each contract states which clips were viewed.', '']
    Path(sys.argv[1]).write_text('\n'.join(text))
    print('wrote', sys.argv[1], '| rows', len(rows), '| gloss-only', len(gloss_only))


if __name__ == '__main__':
    main()
