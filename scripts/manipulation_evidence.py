"""Package and independently replay Task 17/19 evidence using Python stdlib."""
import argparse
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import tempfile

REPO = Path(__file__).resolve().parents[1]
TASKS = {17: 'breakfast_preparation', 19: 'product_photography'}
SCORE_KEYS = ('success', 'persona', 'checks', 'metrics', 'execution_evidence',
              'task_execution_verified', 'evaluation_scope')
FILES = ('trace.json.gz', 'report.json', 'sources.json', 'command.json',
         'initial.png', 'final.png', 'peak.png', 'camera_view.png', 'rollout.mp4')


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Expected a relative path: ' + str(relative))
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Path escapes evidence/source root')
    return resolved


def task_module(task):
    return importlib.import_module('tasks.' + TASKS[task] + '.task_logic')


def cases(task):
    profiles = ('A', 'B') if task == 17 else ('A', 'B', 'C')
    control_persona = 'B' if task == 17 else 'A'
    return {**{p: (p, 'baseline', True) for p in profiles},
            'noop': (control_persona, 'noop', False),
            'wrong': (control_persona, 'wrong_food' if task == 17 else 'wrong_view', False)}


def required_sources(task):
    folder = REPO / 'tasks' / TASKS[task]
    paths = list(folder.glob('*.py')) + list((folder / 'config').glob('*.json'))
    paths += list((folder / 'scenes').glob('*.usda'))
    paths += list((REPO / 'tasks/beverage_selection/_support').glob('*.py'))
    paths += [REPO / 'scripts' / n for n in ('persona_task_logic.py', 'draft_task_logic.py',
                                            'manipulation_scoring.py', 'manipulation_evidence.py')]
    paths += [REPO / 'home_backgrounds' / (TASKS[task] + '_home_initial.usda'),
              REPO / 'tasks/beverage_selection/config/physical_execution.json']
    return {str(p.relative_to(REPO)) for p in paths}



def same_score(left, right):
    """Allow floating-point roundoff across Python versions, never decision changes."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_score(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_score(a, b) for a, b in zip(left, right))
    if type(left) is float and type(right) is float:
        return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-9)
    return type(left) is type(right) and left == right


def verify(task, bundle=None):
    bundle = Path(bundle) if bundle else REPO / 'tasks' / TASKS[task] / 'records'
    manifest = read_json(bundle / 'manifest.json')
    if manifest['schema'] != 1 or manifest['task'] != task:
        raise ValueError('Wrong manifest schema/task')
    expected = cases(task)
    if set(manifest['runs']) != set(expected):
        raise ValueError('Missing or extra acceptance runs')
    module = task_module(task)
    shared_sources = None
    shared_initial = None
    matrix = {}
    for label, (persona, control, success) in expected.items():
        entry = manifest['runs'][label]
        if entry['persona'] != persona or entry['control'] != control or entry['expected_success'] is not success:
            raise ValueError('Incorrect acceptance expectation: ' + label)
        artifacts = entry['artifacts']
        required = {'trace.json.gz', 'report.json', 'sources.json', 'command.json', 'initial.png', 'final.png'}
        if success:
            required |= {'peak.png', 'rollout.mp4'}
        if task == 19:
            required.add('camera_view.png')
        if not required <= set(artifacts) or not set(artifacts) <= set(FILES):
            raise ValueError('Incomplete evidence artifacts: ' + label)
        for name, sha in artifacts.items():
            path = inside(bundle, label + '/' + name)
            if not path.is_file() or path.stat().st_size == 0 or digest(path) != sha:
                raise ValueError('Artifact hash mismatch: ' + label + '/' + name)
        run = bundle / label
        sources = read_json(run / 'sources.json')
        if not required_sources(task) <= set(sources):
            raise ValueError('Incomplete source manifest')
        for name, sha in sources.items():
            path = inside(REPO, name)
            if not path.is_file() or digest(path) != sha:
                raise ValueError('Source hash mismatch: ' + name)
        if shared_sources is not None and sources != shared_sources:
            raise ValueError('Runs were recorded against different source versions')
        shared_sources = sources
        with gzip.open(run / 'trace.json.gz', 'rt') as stream:
            rows = json.load(stream)
        from scripts.manipulation_scoring import validate_trace
        validate_trace(rows, module._logic)
        if shared_initial is not None and rows[0]['objects'] != shared_initial:
            raise ValueError('Runs do not share identical initial object poses')
        shared_initial = rows[0]['objects']
        report = read_json(run / 'report.json')
        replay = module.evaluate_episode(rows, persona)
        if 'error' in replay:
            raise ValueError('Invalid trajectory: ' + replay['error'])
        if report.get('runtime_status') != 'COMPLETED' or report.get('control') != control:
            raise ValueError('Run did not finish with expected control')
        if report.get('initial_objects') != rows[0]['objects'] or report.get('final_object_state') != rows[-1]['objects']:
            raise ValueError('Report poses disagree with trajectory')
        for key in SCORE_KEYS:
            if not same_score(report.get(key), replay.get(key)):
                raise ValueError('Report/replay mismatch: ' + label + '/' + key)
        if replay['success'] is not success:
            raise ValueError('Unexpected acceptance result: ' + label)
        if success:
            matrix[label] = {p: module.evaluate_episode(rows, p)['success'] for p in module.PERSONAS}
            if any(value != (p == persona) for p, value in matrix[label].items()):
                raise ValueError('Cross-persona discrimination failed: ' + label)
    return {'task': task, 'verified': True, 'runs': len(expected), 'cross_persona': matrix,
            'scope': 'Artifact/source integrity and independent trajectory replay; no simulator required.'}


def package(task, runs, out=None):
    out = Path(out) if out else REPO / 'tasks' / TASKS[task] / 'records'
    if out.exists():
        raise ValueError('Use a fresh bundle directory')
    if set(runs) != set(cases(task)):
        raise ValueError('Provide all persona runs plus noop and wrong')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.evidence-', dir=out.parent) as temporary:
        staging = Path(temporary)
        manifest = {'schema': 1, 'task': task, 'runs': {}}
        for label, (persona, control, success) in cases(task).items():
            source = Path(runs[label])
            target = staging / label
            target.mkdir()
            hashes = {}
            for name in FILES:
                if (source / name).is_file():
                    shutil.copy2(source / name, target / name)
                    hashes[name] = digest(target / name)
            manifest['runs'][label] = {'persona': persona, 'control': control,
                'expected_success': success, 'artifacts': hashes}
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        result = verify(task, staging)
        staging.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['package', 'verify'])
    parser.add_argument('--task', type=int, choices=TASKS, required=True)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--run', action='append', default=[], metavar='LABEL=DIR')
    args = parser.parse_args()
    try:
        if args.action == 'verify':
            result = verify(args.task, args.bundle)
        else:
            runs = dict(item.split('=', 1) for item in args.run)
            if len(runs) != len(args.run):
                raise ValueError('Duplicate run labels')
            result = package(args.task, runs, args.bundle)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        parser.exit(1, 'Evidence verification failed: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()

