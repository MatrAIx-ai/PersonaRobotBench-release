#!/usr/bin/env python3
"""One CPU-only entrypoint for saved-trajectory persona scoring and aggregation.

No model runner, API client, Isaac application or action replay is invoked.
Original criteria and explicit development adapters get separate result rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {'gait': ('gait3d',), 'ntu': ('ntu120',), 'sign': ('autsl', 'wlasl')}


def plan(snapshot, coverage, ids=None):
    rows = {int(r['clip_id']): r for r in csv.DictReader(Path(snapshot).open())}
    candidates = {int(r['clip_id']) for r in csv.DictReader(Path(coverage).open())
                  if r['criteria_available'] == 'True'}
    chosen = candidates if ids is None else set(ids)
    if not chosen <= candidates or (ids is not None and len(ids) != len(chosen)):
        raise ValueError('Requested IDs must be distinct sources with an existing implemented persona criterion; '
                         'identity/profile metadata alone is not a scoring rule')
    return {family: sorted(n for n in chosen if rows[n]['dataset'] in datasets)
            for family, datasets in SCRIPTS.items()
            if any(rows[n]['dataset'] in datasets for n in chosen)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path,
                   default=ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv')
    p.add_argument('--coverage', type=Path,
                   default=ROOT/'reports/v2d_persona_review_20261112/criteria_coverage.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ids', type=int, nargs='+')
    p.add_argument('--original-only', action='store_true',
                   help='Audit original SIGN compatibility without computing the separate native-window adapter')
    args = p.parse_args()
    jobs = plan(args.snapshot, args.coverage, args.ids)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'scripts'), str(ROOT), env.get('PYTHONPATH', '')])
    summaries, commands = [], []
    for family, ids in jobs.items():
        folder = output/family
        command = [sys.executable, str(ROOT/f'scripts/rescore_saved_{family}_persona.py'),
                   '--snapshot', str(args.snapshot.resolve()), '--coverage', str(args.coverage.resolve()),
                   '--out', str(folder), '--ids', *map(str, ids)]
        if family == 'sign' and args.original_only:
            command += ['--criteria-mode', 'ORIGINAL_FROZEN']
        commands.append(command)
        with (output/f'{family}.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        summaries.append(folder/'summary.json')
        adapter = folder/'versioned_native_adapter/summary.json'
        if adapter.is_file():
            summaries.append(adapter)
    command = [sys.executable, str(ROOT/'scripts/summarize_saved_persona_rescores.py'),
               '--snapshot', str(args.snapshot.resolve()), '--coverage', str(args.coverage.resolve()),
               '--out', str(output/'aggregate')]
    for summary in summaries:
        command += ['--summary', str(summary)]
    commands.append(command)
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    (output/'execution.json').write_text(json.dumps(dict(
        mode='CPU_ONLY_OFFLINE_RESCORING', commands=commands, api_calls=0,
        simulations=0, new_trials=0, originals_modified=False), indent=2)+'\n')


if __name__ == '__main__':
    main()
