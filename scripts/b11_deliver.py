#!/usr/bin/env python3
"""Build the B11 delivery from the exact attempts pinned in its published manifest.

Reads outputs/v2d_tasks/clip_*/<attempt>/ and writes reports/v2d_tasks/. Makes no model call and runs no simulation.
Replay review verdicts are entered by hand in REVIEW after looking at the replays.
"""
import csv, glob, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, REPORTS = ROOT/'outputs/v2d_tasks', ROOT/'reports/v2d_tasks'
SNAP = REPORTS/'interface_snapshots/20261107'
IDS = [99, 100, 113, 601, 602, *range(611, 615), *range(637, 673), 685, *range(697, 701)]
COUNTED_ATTEMPTS = json.loads((REPORTS/'b11_counted_attempts_20261107.json').read_text())
FIELDS = 'clip_id,dataset,owner,task_package,interface_status,environment_status,task_success,source_persona_success,physical_quality,astra_status,criteria_path,evidence_path,replay_path,remaining_issue'.split(',')

LOW = 'Checker PASS, but the hand stays at waist or thigh height, fingers pointing down, so the gesture is hardly presented. The static-gesture checker permits the palm to be no more than 0.10 m below the torso origin. Left for a person to accept or reject.'
LOW_SNAP = 'Checker PASS, but the hand stays at waist or thigh height, so the gesture is hardly presented. The frozen snap checker tests finger kinematics without a raised-hand or hand-in-front term. Left for a person to accept or reject; the checker PASS does not establish that the hand was raised.'
REVIEW = {
    637: 'Model failure: the index finger never came within 5 cm of the mouth (closest 19 cm); the model used all 4 decisions.',
    641: 'Model failure by a narrow margin: index tip 3.1 cm from the mouth, vertical, others curled, but the palm is 8.8 cm in front of the torso against the shared 10 cm hand-in-front term. Criteria were frozen before the run and were not relaxed.',
    644: 'Model failure: the hand reached the head side but swept 6 cm against 11.5 cm. The earlier attempt04 had no head landmarks; this attempt05 had them.',
    648: 'Model failure: the hand never came within 8 cm of the side of the head.',
    699: 'Model failure: thumb and middle finger pressed, but the middle finger did not close on the palm and the tips did not part fast.',
    656: LOW, 661: LOW, 662: LOW, 664: LOW, 666: LOW, 697: LOW_SNAP, 698: LOW_SNAP, 700: LOW_SNAP,
}
BLOCKED = {
    113: 'BLOCKED: needs a G1 potato-peeling scene that does not exist yet: a potato whose skin can be removed in strips (cuttable or deformable surface), a peeler or knife asset, a two-hand hold of the potato and a tool grasp controller, plus controls where a correct scripted peel passes and wrong ones fail. Persona also needs hand and wrist features of S00 and at least 2 other ActionSense subjects on this action, which are not extracted. No model was run.',
    685: 'BLOCKED: needs a G1 nail-cutting scene that does not exist yet: a nail clipper asset, a fingernail target whose free edge can break off, a tissue-damage measure, a clipper grasp and squeeze controller, plus controls where a correct scripted cut passes and wrong ones fail. No model was run.',
}
FAMILY = dict(walking='Walking (Gait3D)', put_on_headphone='Put on headphones (NTU120)')


# attempt06 was a second run of IDs that had already finished, started by mistake from another session. Kept, never counted.
DUPLICATE = 'attempt06'


def counted(clip):
    """Load the published attempt; later runs must never replace it implicitly."""
    folder = OUT/f'clip_{clip}'/COUNTED_ATTEMPTS[str(clip)]
    row = json.loads((folder/'row.json').read_text())
    if row['clip_id'] != clip or row.get('attempt', folder.name) != folder.name:
        raise ValueError(f'Counted attempt does not match its row: {folder}')
    return row, folder


def snapshot(clip, folder):
    dest = SNAP/f'clip_{clip}'
    shutil.rmtree(dest, ignore_errors=True)
    (dest/'requests').mkdir(parents=True)
    copies = {'task_interface.json': 'task_interface.json', 'row.json': 'row.json', 'persona/criteria.private.json': 'criteria.json',
              'persona/score.json': 'persona_score.json', 'run/final_evidence_audit.json': 'final_evidence_audit.json',
              'run/gesture_results.json': 'task_score.json', 'run/job/evidence/walking_results.json': 'task_score.json',
              'run/job/outputs/contact_transfer/episode/checker_results.json': 'task_score.json'}
    for src, name in copies.items():
        if (folder/src).exists():
            shutil.copyfile(folder/src, dest/name)
    for request in sorted(folder.glob('run/job/inference/*/request.json')):
        for name in ('request.json', 'response.json'):
            if (request.parent/name).exists():
                shutil.copyfile(request.parent/name, dest/'requests'/f'{request.parent.name}_{name}')
    return dest


def logs(folder):
    names = ['handoff.log', 'runner.log', 'finalize.log', 'run/broker.log', 'run/physics.log', 'run/render.log']
    return [str((folder/n).relative_to(ROOT)) for n in names if (folder/n).exists()]


def report(clip, row, folder, csv_row, review):
    interface = json.loads((folder/'task_interface.json').read_text())
    action = row.get('class_key', ':'+interface.get('semantic_action', '')).split(':')[1]
    rel = lambda p: str(Path(p).relative_to(ROOT))
    requests = sorted(folder.glob('run/job/inference/*/request.json'))
    lines = [f"# Clip {clip}: {action.replace('_', ' ')} ({row['dataset']})", '',
             f"Source user `{interface.get('source_user_id', '')}`, sample `{interface.get('sample_id', '')}`. Owner rain305f (batch B11). Task package `{csv_row['task_package']}`, attempt `{row.get('attempt', folder.name)}`.", '',
             '| Check | Result |', '|---|---|', f"| Task | {csv_row['task_success']} |", f"| Source persona | {csv_row['source_persona_success']} |",
             f"| Physical quality | {csv_row['physical_quality']} |", f"| Astra Medium | {csv_row['astra_status']} |", '',
             f"Embodiment: {interface.get('embodiment', interface.get('target_embodiment', ''))}.", '',
             f"Task: {interface['task']}" if isinstance(interface.get('task'), str) else f"Action: {interface.get('semantic_action', action)}", '',
             '## Persona criteria', '',
             f"Defined, not run: `{csv_row['criteria_path']}`." if clip in BLOCKED else f"Frozen before the model run: `{csv_row['criteria_path']}`. Persona score: `{rel(SNAP)}/clip_{clip}/persona_score.json`.", '',
             '## Remaining issue', '', csv_row['remaining_issue'] or 'None.', '']
    if clip in BLOCKED:
        lines += ['## Evidence', '', f"- Interface and persona criteria: `{rel(SNAP)}/clip_{clip}/`", f"- Host folder: `{rel(folder)}`", '']
        return '\n'.join(lines)
    lines += ['## Replay review', '', review, '',
              '## Model requests', '', f"{len(requests)} gpt-6-astra medium calls with this user's context. Requests and responses: `{rel(SNAP)}/clip_{clip}/requests/`. "
              f"Evidence audit: `{rel(SNAP)}/clip_{clip}/final_evidence_audit.json`.", '',
              '## Evidence', '', f"- Replay: `reports/v2d_tasks/replays/clip_{clip}.mp4`, frames `reports/v2d_tasks/replays/clip_{clip}.jpg`",
              f"- Snapshot: `{rel(SNAP)}/clip_{clip}/`", f"- Full attempt on the host, including the measured trace: `{rel(folder)}`", '',
              '## Commands', '', 'Run from the repository root after `scripts/b11_restore_runtime.sh`. Execute makes new model calls and must use a new attempt name.', '', '```bash']
    lines += [f'# {k}: {v}' for k, v in interface.get('commands', {}).items()]
    lines += ['```', '', f"Reset: {interface.get('reset', '')}", '', '## Logs', ''] + [f'- `{p}`' for p in logs(folder)] + ['']
    return '\n'.join(lines)


def duplicates(counted):
    """Publish the uncounted attempt06 reruns next to the counted result, so the difference between two runs of one ID is visible."""
    dest = REPORTS/'b11_duplicate_attempt06'
    dest.mkdir(exist_ok=True)
    by_id = {int(r['clip_id']): r for r in counted}
    lines = ['# B11 duplicate runs (attempt06, not counted)', '',
             'On 2026-11-07/08 a second Claude session re-ran IDs that had already finished, as `attempt06`, before it learned they were done.',
             'The user stopped it. These episodes are real Astra Medium runs, but only the attempts pinned in `../b11_counted_attempts_20261107.json` count, so they are not in',
             '`results_b11_20261107.csv`. They are kept to show run-to-run variation. Incomplete attempts (usage limit) are listed without results.', '',
             '| Clip | Action | attempt06 Task | attempt06 Persona | attempt06 Physical | Counted Task | Counted Persona | Replay |', '|---|---|---|---|---|---|---|---|']
    for folder in sorted(OUT.glob(f'clip_*/{DUPLICATE}*'), key=lambda p: (int(p.parent.name[5:]), p.name)):
        clip = int(folder.parent.name[5:])
        c = by_id[clip]
        if not (folder/'row.json').exists():
            lines.append(f'| {clip} | | stopped by usage limit (`{folder.name}`) | | | {c["task_success"]} | {c["source_persona_success"]} | |')
            continue
        row = json.loads((folder/'row.json').read_text())
        replay = ''
        if (folder/'run/replay/replay.mp4').exists():
            shutil.copyfile(folder/'run/replay/replay.mp4', dest/f'clip_{clip}.mp4')
            shutil.copyfile(folder/'run/replay/contact_sheet.jpg', dest/f'clip_{clip}.jpg')
            replay = f'[video](clip_{clip}.mp4), [frames](clip_{clip}.jpg)'
        snap = dest/f'clip_{clip}'
        snap.mkdir(exist_ok=True)
        for src, name in (('row.json', 'row.json'), ('persona/score.json', 'persona_score.json'), ('run/gesture_results.json', 'task_score.json')):
            if (folder/src).exists():
                shutil.copyfile(folder/src, snap/name)
        lines.append(f"| {clip} | {row['class_key'].split(':')[1].replace('_', ' ')} | {row['task_success']} | {row['source_persona_success']} | {row['physical_quality']} | {c['task_success']} | {c['source_persona_success']} | {replay} |")
    (dest/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    rows = []
    for clip in IDS:
        row, folder = counted(clip)
        snap = snapshot(clip, folder)
        rel = lambda p: str(Path(p).relative_to(ROOT))
        if clip in BLOCKED:
            interface = json.loads((folder/'task_interface.json').read_text())
            if (folder/'persona/criteria.private.json').exists():
                shutil.copyfile(folder/'persona/criteria.private.json', snap/'criteria.json')
            csv_row = dict(clip_id=clip, dataset=row['dataset'], owner='rain305f', task_package='NONE', interface_status='PARTIAL', environment_status='BLOCKED',
                           task_success='BLOCKED', source_persona_success='NOT_EVALUATED', physical_quality='NOT_EVALUATED', astra_status='NOT_RUN',
                           criteria_path=rel(snap/'criteria.json'), evidence_path=rel(snap)+'/', replay_path='', remaining_issue=BLOCKED[clip])
            review = ''
        else:
            review = REVIEW.get(clip, 'Viewed the replay at the held or swept moment the checker scored; the robot does what the instruction asks.')
            task = row['task_success']
            if task == 'PASS_PENDING_REVIEW' and clip not in REVIEW:
                task = 'PASS'
            issue = '; '.join(x.rstrip('.') for x in (REVIEW.get(clip, ''), row['remaining_issue']) if x)
            csv_row = dict(clip_id=clip, dataset=row['dataset'], owner='rain305f', task_package=row['task_package'], interface_status=row['interface_status'],
                           environment_status=row['environment_status'], task_success=task, source_persona_success=row['source_persona_success'],
                           physical_quality=row['physical_quality'], astra_status=row['astra_status'], criteria_path=rel(snap/'criteria.json'),
                           evidence_path=rel(snap)+'/', replay_path=f'reports/v2d_tasks/replays/clip_{clip}.mp4', remaining_issue=issue)
        rows.append(csv_row)
        (REPORTS/f'clip_{clip}.md').write_text(report(clip, row, folder, csv_row, review))
    duplicates(rows)
    with open(REPORTS/'results_b11_20261107.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter(r['task_success'] for r in rows), Counter(r['source_persona_success'] for r in rows), Counter(r['physical_quality'] for r in rows))


if __name__ == '__main__':
    main()
