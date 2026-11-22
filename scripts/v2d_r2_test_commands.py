"""Run the published score and replay commands on copies of saved attempts and compare the outputs.

Each copy loses its derived outputs, and the commands rebuild them. Checker outputs must match byte for
byte. Replays are compared by PSNR, because the renderer's sampling noise differs between runs. Makes no
model call and leaves the original attempts unchanged.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import v2d_r2_commands

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/v2d_tasks'
TESTS = OUT / '_command_tests'
SIGNING = dict(remove=['run/semantic_result', 'run/semantic_assessment_binding.json', 'run/semantic_evaluation.log', 'run/actual_collider_guard', 'run/job/evidence_review_attempt01', 'run/job/evidence_review_attempt01.log'],
               exact=['run/semantic_result/result.json', 'run/actual_collider_guard/result.json'], replay='run/job/evidence_review_attempt01/replay.mp4')
WALKING = dict(remove=['run/replay', 'run/job/evidence/walking_results.json'], exact=['run/job/evidence/walking_results.json'], replay='run/replay/replay.mp4')
CONTACT = dict(remove=['run/replay', 'run/physics/original_checker_report.json', 'run/final_evidence_audit.json', 'progress/run_replay01.log', 'progress/run_replay01.process.json'],
               exact=['run/physics/original_checker_report.json'], replay='run/replay/replay.mp4')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def family(row):
    return WALKING if row['dataset'] == 'gait3d' else CONTACT if row['dataset'].startswith('ntu') else SIGNING


def psnr(first, second):
    done = subprocess.run(['ffmpeg', '-v', 'info', '-i', str(first), '-i', str(second), '-lavfi', 'psnr', '-f', 'null', '-'], capture_output=True, text=True)
    found = re.findall(r'PSNR.*average:([\d.]+|inf)', done.stderr)
    return float(found[-1]) if found else None


def repoint(source, target):
    """Relative links in a job reach outside the attempt, so they break in a copy elsewhere."""
    for link in target.rglob('*'):
        if link.is_symlink() and not link.exists():
            origin = (source / link.relative_to(target)).resolve()
            link.unlink()
            link.symlink_to(origin)


def test(row, classes):
    source = ROOT / row['evidence_path']
    target = TESTS / source.relative_to(OUT)
    spec = family(row)
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, symlinks=True)
    repoint(source, target)
    for name in spec['remove']:
        path = target / name
        shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    commands = v2d_r2_commands.for_row(row, classes, str(target.relative_to(ROOT)))
    steps = []
    for command in dict.fromkeys(c.split('  #')[0] for c in commands['score'] + commands['replay']):
        done = subprocess.run(['bash', '-c', f"{commands['setup']} && {command}"], cwd=ROOT, capture_output=True, text=True)
        steps.append(dict(command=command.replace(str(target.relative_to(ROOT)), row['evidence_path']), exit=done.returncode))
    exact = {name: (target / name).is_file() and sha(target / name) == sha(source / name) for name in spec['exact']}
    video = target / spec['replay']
    return dict(clip_id=row['clip_id'], attempt=row['attempt'], steps=steps, byte_identical=exact, replay_psnr_db=psnr(source / spec['replay'], video) if video.is_file() else None)


def main():
    from v2d_r2_report import latest_rows, read
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', type=int, nargs='+', required=True)
    p.add_argument('--out', type=Path, default=ROOT / 'reports/v2d_tasks/command_tests_20261106.json')
    a = p.parse_args()
    rows, classes = latest_rows(), read(ROOT / 'configs/v2d_r2_signing_classes.json')
    results = [test(rows[n], classes) for n in a.ids]
    passed = all(all(s['exit'] == 0 for s in r['steps']) and all(r['byte_identical'].values()) and (r['replay_psnr_db'] or 0) > 35 for r in results)
    a.out.write_text(json.dumps(dict(passed=passed, results=results), indent=2))
    print('passed' if passed else 'FAILED', a.out)


if __name__ == '__main__':
    main()
