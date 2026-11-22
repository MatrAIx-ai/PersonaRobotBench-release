"""Record an actual replay review for one clip attempt, and rebuild per-ID reports and the results CSV.

A row leaves review only here: the caller states what the replay shows. A task PASS needs the frozen
checker and the reviewer to agree, and a reviewer can only downgrade a measured pass. Physical quality
comes from its own checks and never changes the task result.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/v2d_tasks'
REPORTS = ROOT / 'reports/v2d_tasks'
SNAPSHOT = '20261106'
MIN_REPLAY_BYTES = 10000
HEADER = 'clip_id,dataset,owner,task_package,interface_status,environment_status,task_success,source_persona_success,physical_quality,astra_status,criteria_path,evidence_path,replay_path,remaining_issue'.split(',')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def good_replay(row):
    """The render watchdog can leave a stub and retry in a new folder; use the last complete replay."""
    recorded = row.get('replay_path')
    if not recorded:
        return None
    path = ROOT / recorded
    if path.is_file() and path.stat().st_size >= MIN_REPLAY_BYTES:
        return recorded
    found = sorted(p for p in path.parent.parent.glob('evidence_review_attempt*/replay.mp4') if p.stat().st_size >= MIN_REPLAY_BYTES)
    return str(found[-1].relative_to(ROOT)) if found else recorded


def near_sheet(row):
    """The review sheet beside the replay, tiled from its frames when a retried render has none yet."""
    folder = (ROOT / row['replay_path']).parent
    sheet = folder / 'review_sheet.png'
    frames = sorted(folder.glob('frame_*.png'))
    if frames and not sheet.is_file():
        from PIL import Image, ImageDraw
        images = [Image.open(f).convert('RGB') for f in frames]
        width, height = images[0].size
        columns = min(3, len(images))
        canvas = Image.new('RGB', (columns * width, -(-len(images) // columns) * (height + 22)), 'white')
        draw = ImageDraw.Draw(canvas)
        for i, (frame, image) in enumerate(zip(frames, images)):
            x, y = (i % columns) * width, (i // columns) * (height + 22)
            canvas.paste(image, (x, y + 22))
            draw.text((x + 4, y + 3), f'Saved-state near render {frame.stem}', fill='black')
        canvas.save(sheet)
    return sheet


def review(n, attempt, verdict, observation, remaining, viewed):
    """Only the sheets named in viewed are recorded as seen."""
    folder = OUT / f'clip_{n}' / attempt
    row = read(folder / 'row.json')
    run = folder / 'run'
    row['replay_path'] = good_replay(row)
    sheets = dict(near=near_sheet(row), raw=run / 'raw_review/sheet.png', contact=run / 'replay/contact_sheet.jpg')
    images = [sheets[name] for name in viewed if sheets[name].is_file()]
    if len(images) != len(viewed):
        raise FileNotFoundError(f'Missing review sheets for clip {n}')
    if verdict == 'pass' and row['task_success'] != 'PASS_PENDING_REVIEW':
        raise ValueError(f'Clip {n} did not pass its measured checks; a review cannot promote it')
    (folder / 'visual_review.json').write_text(json.dumps(dict(viewed=True, reviewer='Claude Code actual image view', verdict=verdict, observations=observation, images={str(p.relative_to(ROOT)): sha(p) for p in images},
                                                               utc=datetime.now(timezone.utc).isoformat()), indent=2, ensure_ascii=False))
    if row['task_success'] == 'PASS_PENDING_REVIEW':
        row['task_success'] = 'PASS' if verdict == 'pass' else 'FAILED_POLICY'
    if verdict != 'pass' and row['source_persona_success'] == 'PASS':
        row['source_persona_success'] = 'NOT_EVALUATED'
    if remaining:
        row['remaining_issue'] = remaining
    row['review_pending'] = False
    (folder / 'row.json').write_text(json.dumps(row, indent=2, ensure_ascii=False))
    print(n, row['task_success'], row['source_persona_success'], row['physical_quality'])


def covered(n, attempt, representative, rep_attempt):
    """A byte-identical measured trace shares its reviewed representative's verdict; it is not a separate viewing."""
    folder = OUT / f'clip_{n}' / attempt
    source = OUT / f'clip_{representative}' / rep_attempt
    trace = lambda f: sha(f / 'run/job/evidence/trace.json')
    if trace(folder) != trace(source):
        raise ValueError(f'Clip {n} trace differs from clip {representative}; it needs its own review')
    verdict = read(source / 'visual_review.json')
    if not verdict['viewed']:
        raise ValueError('The representative must have been viewed directly')
    row = read(folder / 'row.json')
    (folder / 'visual_review.json').write_text(json.dumps(dict(viewed=False, represented_by=representative, trace_sha256=trace(folder), verdict=verdict['verdict'], observations=f"Not viewed separately. Measured trace is byte-identical to clip {representative}, whose replay was viewed: {verdict['observations']}", utc=datetime.now(timezone.utc).isoformat()), indent=2, ensure_ascii=False))
    if row['task_success'] == 'PASS_PENDING_REVIEW':
        row['task_success'] = 'PASS' if verdict['verdict'] == 'pass' else 'FAILED_POLICY'
    row['review_pending'] = False
    (folder / 'row.json').write_text(json.dumps(row, indent=2, ensure_ascii=False))
    print(n, row['task_success'], 'covered by', representative)


def latest_rows():
    best = {}
    for path in sorted(OUT.glob('clip_*/*/row.json')):
        row = read(path)
        row['attempt_dir'] = path.parent
        row['replay_path'] = good_replay(row)
        if row.get('astra_status') != 'INFRASTRUCTURE_FAILURE' or row['clip_id'] not in best:
            best[row['clip_id']] = row
    return best


def clip_report(row):
    folder = row['attempt_dir']
    criteria, score = read(folder / 'persona/criteria.private.json'), read(folder / 'persona/score.json')
    interface = read(folder / 'task_interface.json')
    review_file = folder / 'visual_review.json'
    lines = [f"# Clip {row['clip_id']}: {interface['semantic_action']} ({row['dataset']})", '',
             f"Source user `{interface['source_user_id']}`, sample `{interface['sample_id']}`. Task package `{row['task_package']}`.", '',
             '| Check | Result |', '|---|---|', f"| Task | {row['task_success']} |", f"| Source persona | {row['source_persona_success']} |", f"| Physical quality | {row.get('physical_quality', 'NOT_EVALUATED')} |",
             f"| Astra Medium | {row['astra_status']} |", '', f"Embodiment: {interface['embodiment']}.", '', '## Persona criteria', '']
    if criteria['constraints']:
        for c in criteria['constraints']:
            lines.append(f"- `{c['feature']}`: frozen ratio interval {c['minimum']:.2f} to {c['maximum']:.2f}, from {len(c['evidence'])} independent recordings. {c['applicability']}.")
        for c in score['checks']:
            lines.append(f"- Measured `{c['feature']}`: {c['status']}" + (f", ratio {c['ratio']:.2f}" if 'ratio' in c else f" ({c.get('reason')})"))
    else:
        lines.append('Not evaluated: ' + str(criteria.get('reason')))
    for s in criteria.get('skipped', []):
        lines.append(f"- `{s['feature']}` not used: {s['reason']}")
    lines += ['', '## Remaining issue', '', row.get('remaining_issue') or 'None recorded.', '', '## Evidence', '', f"- Replay: `reports/v2d_tasks/replays/clip_{row['clip_id']}.mp4`", f"- Snapshot: `reports/v2d_tasks/interface_snapshots/{SNAPSHOT}/clip_{row['clip_id']}/`",
              f"- Task package: see `motion_player/task_models/candidates/v2d_r2_index.json`", f"- Full attempt on the host, including the measured trace: `{row['evidence_path']}`"]
    if review_file.is_file():
        lines += ['', '## Replay review', '', read(review_file)['observations']]
    audit_file = folder / 'request_audit.json'
    if audit_file.is_file():
        audit = read(audit_file)
        lines += ['', '## Model requests', '', f"{audit['model_calls']} gpt-6-astra medium calls; {audit['requests_with_user_context']} saved requests hold this user's context. Audit {'passed' if audit['passed'] else 'FAILED'}: `{row['evidence_path']}/request_audit.json`.",
                  f"Requests and responses: `reports/v2d_tasks/interface_snapshots/{SNAPSHOT}/clip_{row['clip_id']}/`."]
    commands = interface['commands']
    lines += ['', '## Commands', '', 'Run from the repository root. Score and replay commands use saved evidence and make no model call.', '', '```bash', commands['setup'], f"# execute: {commands['execute']}"]
    for name in ('score', 'replay'):
        steps = commands.get(name, [])
        lines += [f'# {name}'] + ([steps] if isinstance(steps, str) else steps)
    lines += ['```', '', f"Reset: {commands.get('reset', interface.get('reset'))}", '', '## Logs', '']
    root = ROOT.resolve()
    logs = sorted(p.resolve().relative_to(root) for pattern in ('*.log', 'run/*.log') for p in folder.glob(pattern))
    lines += [f'- `{p}`' for p in logs]
    return '\n'.join(lines) + '\n'


def rebuild():
    REPORTS.mkdir(parents=True, exist_ok=True)
    rows = latest_rows()
    with (REPORTS / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=HEADER, extrasaction='ignore')
        writer.writeheader()
        for n in sorted(rows):
            writer.writerow({k: rows[n].get(k, 'NOT_EVALUATED') for k in HEADER})
    for n, row in rows.items():
        (REPORTS / f'clip_{n}.md').write_text(clip_report(row))
    print(len(rows), 'rows')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('review')
    r.add_argument('--id', type=int, required=True)
    r.add_argument('--attempt', default='attempt01')
    r.add_argument('--verdict', choices=['pass', 'fail'], required=True)
    r.add_argument('--observation', required=True)
    r.add_argument('--remaining', default='')
    r.add_argument('--viewed', nargs='+', choices=['near', 'raw', 'contact'], default=['near', 'raw'])
    c = sub.add_parser('covered')
    c.add_argument('--ids', type=int, nargs='+', required=True)
    c.add_argument('--attempt', default='attempt01')
    c.add_argument('--same-as', type=int, required=True)
    c.add_argument('--same-as-attempt', default='attempt01')
    sub.add_parser('rebuild')
    a = p.parse_args()
    if a.command == 'review':
        review(a.id, a.attempt, a.verdict, a.observation, a.remaining, a.viewed)
    if a.command == 'covered':
        for n in a.ids:
            covered(n, a.attempt, a.same_as, a.same_as_attempt)
    rebuild()


if __name__ == '__main__':
    main()
