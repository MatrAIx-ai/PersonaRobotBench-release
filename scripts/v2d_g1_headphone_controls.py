"""Scripted put-on controls for one headphone clip on the installed Isaac version, using the released driver.

The correct control must pass the released checker and the no-action control must fail it. Writes the
controls file that scripts/b09_contact_run.py requires. No model is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from components_runtime import resolve_runtime

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT/'outputs/v2d_tasks/_headphone_dev'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=int, required=True)
    a = p.parse_args()
    row = next(r for r in json.loads((ROOT/'motion_player/interaction/release_index.json').read_text())['rows'] if int(r['number']) == a.clip)
    job = DEV/f'controls_{a.clip}'; (job/'scripts').mkdir(parents=True)
    for path in (ROOT/row['output_root']/row['tag']/'tested_scripts').glob('*.py'):
        shutil.copy2(path, job/'scripts'/path.name)
    shutil.copy2(ROOT/'scripts/motion_criteria.py', job/'scripts/motion_criteria.py')
    for name in ('motion_player', 'persona_robot_bench', 'supply_rack', 'success_check', 'data'):
        (job/name).symlink_to(ROOT/name)
    runtime = resolve_runtime(ROOT); env = runtime.environment(job)
    env['PYTHONPATH'] = f"{job/'scripts'}:{job}:{job/'success_check'}"
    results = []
    for name, flags, expected in (('positive', [], 'PASS'), ('no_action', ['--no-action'], 'FAIL')):
        with runtime.lock(), (job/f'{name}.log').open('x') as log:
            subprocess.run(runtime.command(['scripts/experiment_headphone_contact.py', '--number', a.clip, '--tag', name, '--scene', row['scene'], *flags]),
                           cwd=job, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
        report = json.loads((job/'outputs/contact_transfer'/name/'verification.json').read_text())
        results.append(dict(name=name, expected=expected, outcome=report['task_outcome'], physics_validation=report['physics_validation'], checker_path=str(job/'scripts/interaction_scoring.py'), checker_sha256=sha(job/'scripts/interaction_scoring.py')))
    status = 'PASS_CONTROLS' if all(r['outcome'] == r['expected'] and r['physics_validation'] == 'PASS' for r in results) else 'FAIL_CONTROLS'
    (DEV/f'controls_{a.clip}.json').write_text(json.dumps(dict(status=status, clip=a.clip, controls=results), indent=2)+'\n')
    print(a.clip, status, [(r['name'], r['outcome']) for r in results], flush=True)


if __name__ == '__main__':
    main()
