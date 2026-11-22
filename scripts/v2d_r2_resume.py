"""Run the remaining round-2 clips unattended, waiting out Codex usage limits.

Each pass archives attempts that hit the limit, runs the pending signing and walking clips side by side,
and stops at the next limit. The shared GPU lock serializes episodes. It reads the reset time from the
limit message and sleeps until then; --now ignores a limit already known at start, for when the account
was reset early. It runs models only through the existing queues and adopts nothing: rows stay pending review.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/v2d_tasks'
ARCHIVE = OUT / '_usage_limit_attempts'
LOG = OUT / 'resume.log'


def say(text):
    with LOG.open('a') as f:
        f.write(f'{datetime.now().isoformat(timespec="seconds")} {text}\n')


def pending():
    classes = json.loads((ROOT / 'configs/v2d_r2_signing_classes.json').read_text())
    signing = [n for v in classes.values() for n in v['ids']]
    walking = list(range(1, 49))
    done = set()
    for path in glob.glob(str(OUT / 'clip_*/attempt*/row.json')):
        row = json.loads(Path(path).read_text())
        if row['astra_status'] not in ('BLOCKED', 'INFRASTRUCTURE_FAILURE'):
            done.add(row['clip_id'])
    return [n for n in signing if n not in done], [n for n in walking if n not in done]


def archive():
    """Move attempts with no usable episode aside so the clip can run again. Nothing is deleted."""
    ARCHIVE.mkdir(exist_ok=True)
    moved = 0
    for folder in glob.glob(str(OUT / 'clip_*/attempt01')):
        folder = Path(folder)
        row = folder / 'row.json'
        status = json.loads(row.read_text())['astra_status'] if row.is_file() else None
        limited = any('usage limit' in Path(p).read_text().lower() for p in glob.glob(str(folder / 'run/job/inference/*/events.jsonl')))
        unfinished = not row.is_file() and (folder / 'run').exists()
        if status == 'BLOCKED' or (unfinished and limited):
            target = ARCHIVE / f'{folder.parent.name}_{folder.name}_{int(time.time())}'
            shutil.move(str(folder), str(target))
            moved += 1
    return moved


def reset_time():
    """Latest reset time named by a limit message, in this host's local time."""
    newest = None
    for path in glob.glob(str(OUT / 'clip_*/attempt*/run/job/inference/*/events.jsonl')) + glob.glob(str(ARCHIVE / '*/run/job/inference/*/events.jsonl')):
        match = re.search(r'try again at (\w+) (\d+)\w\w, (\d{4}) (\d+:\d+ [AP]M)', Path(path).read_text())
        if match:
            when = datetime.strptime(' '.join(match.groups()), '%b %d %Y %I:%M %p')
            newest = max(newest, when) if newest else when
    return newest


def start(script, ids, log):
    command = [sys.executable, f'scripts/{script}', '--ids', *map(str, ids), '--attempt', 'attempt01']
    return subprocess.Popen(command, cwd=ROOT, stdout=(OUT / log).open('a'), stderr=subprocess.STDOUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--now', action='store_true', help='Ignore the usage limit already recorded at start')
    a = p.parse_args()
    known = reset_time() if a.now else None

    def upcoming():
        when = reset_time()
        return when if when and when != known and when > datetime.now() else None

    end = time.time() + 6 * 86400
    while time.time() < end:
        signing, walking = pending()
        if not signing and not walking:
            say('ALL_CLIPS_EXECUTED')
            (OUT / 'resume_finished.json').write_text(json.dumps(dict(utc=datetime.now().isoformat())))
            return
        when = upcoming()
        if when:
            say(f'waiting for usage reset at {when}; {len(signing)} signing and {len(walking)} walking pending')
            time.sleep((when - datetime.now()).total_seconds() + 180)
        say(f'archived {archive()} limit-hit attempts')
        signing, walking = pending()
        before = len(signing) + len(walking)
        jobs = {}
        if signing:
            jobs[f'signing pass: {len(signing)} clips'] = start('v2d_r2_signing_queue.py', signing, 'queue_signing.log')
        if walking:
            jobs[f'walking pass: {len(walking)} clips'] = start('v2d_r2_walking_run.py', walking, 'queue_walking.log')
        for name, job in jobs.items():
            say(f'{name}, exit {job.wait()}')
        archive()
        signing, walking = pending()
        if len(signing) + len(walking) >= before and not upcoming():
            say('no progress and no usage limit; stopping for diagnosis')
            return


if __name__ == '__main__':
    main()
