"""Re-score the stored two-hand runs with the current checkers after a checker correction, and record every run whose outcome
now differs from the one recorded when it ran. The hand-hand distances are recomputed from each run's recorded trace and scene
hulls; the run folders stay as they are, and wlasl_summary.py shows the re-scored outcomes from this record.

Only runs that the checker scored when they ran are re-scored: runs that stopped early (an exhausted decision budget, an
interrupted inference, an error) keep their recorded outcome.

usage (from the worktree root): python scripts/tools/rescore_two_hand.py <out json> [--jobs N]
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'scripts'))
import components_sign_humanoid_metrics as M  # noqa: E402

W = Path('outputs/wlasl_team')
SCORERS = {'two_hand_opening': M.score_two_hand_opening, 'two_hand_shake': M.score_two_hand_shake,
           'two_hand_circle': M.score_two_hand_circle, 'two_hand_rest': M.score_two_hand_rest,
           'two_hand_orbit_land': M.score_two_hand_orbit_land, 'two_hand_depart': M.score_two_hand_depart,
           'two_hand_forearm_pass': M.score_two_hand_forearm_pass, 'two_hand_alternate': M.score_two_hand_alternate}


def scored_runs():
    """Run folders whose contract has a two-hand family and whose recorded outcome came from the checker."""
    out = []
    for ep in sorted(W.glob('*/episode')):
        try:
            v = json.loads((ep / 'verification.json').read_text())
        except (OSError, ValueError):
            continue
        if (v.get('task_outcome') not in ('PASS', 'FAIL') or v.get('termination') or v.get('error') or not v.get('joint_limits_rad')
                or 'scoring' not in v):
            continue
        if json.loads(Path(v['parameters']['contract']).read_text()).get('family') in SCORERS:
            out.append(ep.parent)
    return out


def rescore(run):
    ep = run / 'episode'
    v = json.loads((ep / 'verification.json').read_text())
    contract = json.loads(Path(v['parameters']['contract']).read_text())
    rows = json.loads((ep / 'measurements.json').read_text())
    rows = rows['rows'] if isinstance(rows, dict) else rows
    spec = json.loads((ep / 'scene.json').read_text())
    new = rows
    if spec.get('hand_hulls'):
        frames = {round(f['t'], 6): f for f in json.loads((ep / 'trace.json').read_text())}
        missing = [r['t'] for r in rows if 'hands_separation_m' in r and round(r['t'], 6) not in frames]
        if missing:
            raise ValueError(f'{run.name}: no trace frame at t = {missing[:3]}')
        new = [{**r, **M.hand_contact(frames[round(r['t'], 6)], spec)} if 'hands_separation_m' in r else r for r in rows]
    s = SCORERS[contract['family']](new, contract['criteria'], v['joint_limits_rad'])
    smallest = lambda rs: min((r['hands_separation_m'] for r in rs if 'hands_separation_m' in r), default=None)
    return {'run': run.name, 'recorded': v['task_outcome'], 'rescored': s['outcome'],
            'failed_checks': [k for k, ok in s.get('checks', {}).items() if not ok],
            'min_hands_separation_recorded_m': smallest(rows), 'min_hands_separation_rescored_m': smallest(new)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    a = p.parse_args()
    runs = scored_runs()
    with Pool(a.jobs) as pool:
        results = sorted(pool.imap_unordered(rescore, runs), key=lambda r: r['run'])
    code = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', 'scripts'], capture_output=True, text=True, check=True).stdout.strip())
    changed = [r for r in results if r['rescored'] != r['recorded']]
    record = {'scope': 'Stored two-hand runs re-scored with the current checkers; outcomes that differ from the recorded ones',
              'code': code, 'uncommitted_script_changes': dirty, 'date': date.today().isoformat(),
              'runs_rescored': len(results), 'runs_changed': len(changed), 'changed': changed}
    a.out.write_text(json.dumps(record, indent=1) + '\n')
    print(f'{len(results)} runs re-scored, {len(changed)} changed: ' + ', '.join(f"{r['run']} {r['recorded']}->{r['rescored']}" for r in changed))


if __name__ == '__main__':
    main()
