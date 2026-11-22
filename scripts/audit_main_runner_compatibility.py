#!/usr/bin/env python3
"""Compare seven merged legacy runners against an explicit Git reference.

This executes both versions with CPU-only Isaac/USD mocks. It checks preserved
scene choices, control calls and native report fields, not physical simulation.
The reference is read with git show; task files are never changed. Example:

    python scripts/audit_main_runner_compatibility.py --reference origin/main \
        --output /tmp/runner-compatibility.json
"""
import argparse
from datetime import date
import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from persona_bridge.catalog import task_catalog
from persona_robot_bench.evaluation.synthetic_evaluator import TASK_PACKAGES, load_task_logic


def module(name, **values):
    result = types.ModuleType(name)
    result.__dict__.update(values)
    return result


def episode(code, package, persona, home, policy_kind):
    logic = load_task_logic(package, ROOT)
    state = logic.initial_state()
    native = (logic.evaluate(state, persona) if package == 'shared_desk'
              else logic.evaluate(state, persona, require_contacts=True))
    native['checks']['objects_stationary'] = True
    if package != 'shared_desk':
        native['final_object_state'] = deepcopy(state)
    events = []
    observation = {'objects': deepcopy(state), 'robot': {'joint_names': ['fixture_joint'], 'joint_positions_rad': [0.]}}

    class FakeTask:
        def reset(self, **kw): events.append(['reset', kw])
        def observations(self): return deepcopy(observation)
        def object_state(self): return deepcopy(state)
        def score(self): return deepcopy(native)
        def apply_joint_targets(self, action): events.append(['action', deepcopy(action)])

    def policy_factory(task):
        assert isinstance(task, FakeTask)
        def step(obs, dt):
            events.append(['policy', dt, obs])
            return {'joint_targets_rad': {'fixture_joint': .1} if policy_kind == 'action' else {}, 'done': policy_kind == 'action'}
        return types.SimpleNamespace(step=step)

    def open_stage(path):
        events.append(['scene', path])
        return True

    noop = lambda *args, **kwargs: None
    app = types.SimpleNamespace(update=lambda: events.append(['update']), close=lambda: events.append(['close']), is_running=lambda: True)
    stage = MagicMock(name='cpu_only_stage')
    prim = MagicMock(name='cpu_only_prim')
    prim.IsA.return_value = True
    prim.GetName.return_value = 'left_hand_thumb_joint'
    stage.GetPrimAtPath.return_value = prim
    usd = module('omni.usd', get_context=lambda: types.SimpleNamespace(open_stage=open_stage, get_stage=lambda: stage))
    timeline = module('omni.timeline', get_timeline_interface=lambda: types.SimpleNamespace(play=lambda: events.append(['play']), pause=lambda: events.append(['pause'])))
    sim = types.SimpleNamespace(setup_simulation=lambda **kw: events.append(['setup', kw]), step=lambda: events.append(['physics_step']))
    stage_utils = module('isaacsim.core.experimental.utils.stage', open_stage=open_stage)
    modules = {
        'task_logic': logic,
        'isaac_task': module('isaac_task', PersonalizedTask=lambda persona: FakeTask(), SharedDeskTask=lambda persona: FakeTask(), as_numpy=lambda value: value),
        'fixture_legacy_policy': module('fixture_legacy_policy', create=policy_factory),
        'isaacsim': module('isaacsim', SimulationApp=lambda config: app),
        'isaacsim.core': module('isaacsim.core'),
        'isaacsim.core.experimental': module('isaacsim.core.experimental'),
        'isaacsim.core.experimental.utils': module('isaacsim.core.experimental.utils', stage=stage_utils),
        'isaacsim.core.experimental.utils.stage': stage_utils,
        'isaacsim.core.simulation_manager': module('isaacsim.core.simulation_manager', SimulationManager=sim),
        'isaacsim.core.rendering_manager': module('isaacsim.core.rendering_manager', RenderingManager=types.SimpleNamespace(render=lambda: events.append(['render']))),
        'isaacsim.storage': module('isaacsim.storage'),
        'isaacsim.storage.native': module('isaacsim.storage.native', get_assets_root_path=lambda: 'fixture-assets'),
        'omni': module('omni', usd=usd, timeline=timeline), 'omni.usd': usd, 'omni.timeline': timeline,
        'pxr': module('pxr', Usd=types.SimpleNamespace(PrimRange=lambda robot: [prim] * 43), UsdPhysics=MagicMock(), UsdGeom=MagicMock(), Gf=MagicMock()),
    }
    with tempfile.TemporaryDirectory() as temp:
        report = Path(temp) / 'report.json'
        argv = ['run_task.py', '--mode', 'simulate', '--headless', '--steps', '2', '--persona', persona, '--report', str(report)]
        if home:
            argv += ['--home']
        if policy_kind != 'none':
            argv += ['--policy', 'fixture_legacy_policy:create']
        old_path = list(sys.path)
        try:
            with patch.dict(sys.modules, modules), patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                scope = {'__name__': '_cpu_legacy_runner_audit', '__file__': str(ROOT / package / 'run_task.py')}
                exec(compile(code, scope['__file__'], 'exec'), scope)
                scope['main']()
            result = json.loads(report.read_text())
        finally:
            sys.path[:] = old_path
    return result, events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, help='Main commit or ref to compare without checkout')
    parser.add_argument('--output', type=Path, required=True, help='Fresh JSON report path')
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error('Run without -O; this comparison requires Python assertions')
    output = args.output.resolve()
    if output.exists():
        parser.error('--output already exists; preserve the earlier audit and select a fresh path')
    reference = subprocess.check_output(
        ['git', 'rev-parse', '--verify', '--end-of-options', args.reference + '^{commit}'],
        cwd=ROOT, text=True).strip()
    catalog = task_catalog(repo_root=ROOT)
    records = []
    for package in TASK_PACKAGES:
        relative = package + '/run_task.py'
        original = subprocess.check_output(['git', 'show', reference + ':' + relative], cwd=ROOT, text=True)
        combined = (ROOT / relative).read_text()
        for persona in ('A', 'B'):
            for home in (False, True):
                for policy_kind in ('none', 'noop', 'action'):
                    expected, events_main = episode(original, package, persona, home, policy_kind)
                    actual, events_merged = episode(combined, package, persona, home, policy_kind)
                    assert events_merged == events_main, (package, persona, home, policy_kind, 'runtime events changed')
                    for key, value in expected.items():
                        assert key in actual and actual[key] == value, (package, persona, home, policy_kind, 'native field changed', key)
                    primary = actual['primary_metric']
                    assert primary['eligibility']['policy_episode'] is (policy_kind != 'none')
                    assert actual['policy_steps_executed'] == (0 if policy_kind == 'none' else 2 if policy_kind == 'noop' else 1)
                    records.append({'task': package, 'persona': persona, 'home': home, 'policy': policy_kind,
                        'status': 'PASS', 'native_fields_preserved': len(expected),
                        'runtime_events_equal_to_main': True, 'unified_status_in_mock': primary['status'],
                        'policy_eligibility_matches_expected': True})
    report = {
        'status': 'PASS', 'date': date.today().isoformat(),
        'scope': 'CPU mock comparison only; no Isaac runtime or physical contact validation',
        'main_commit': reference,
        'working_tree_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'registry_task_count': len(catalog), 'task_local_persona_case_count': sum(len(task['cases']) for task in catalog),
        'legacy_tasks_compared': list(TASK_PACKAGES), 'mock_comparison_count': len(records),
        'mock_runs': 2 * len(records),
        'original_scoring_and_control_files_equal_to_main': {},
        'source_hashes': {}, 'cases': records,
        'limitations': [
            'Mock object states and simulated call traces are regression fixtures, not experimentally observed task success.',
            'Only the seven listed legacy runners append the pilot goal-state envelope.',
            'Main shared persona_bridge runner remains unchanged and retains its native scoring coverage.',
            'A/B authored persona cases remain task-local and are not real-human persistent identities.'
        ],
    }
    for relative in ['scripts/task_registry.py', 'scripts/persona_task_runner.py', 'scripts/run_persona_bridge_task.py',
                     *[p + '/' + f for p in TASK_PACKAGES for f in ('task_logic.py','isaac_task.py','config/task.json','config/personas.json','config/reference_goals.json')]]:
        source = ROOT / relative
        if not source.exists():
            continue
        original = subprocess.check_output(['git','show',reference + ':' + relative], cwd=ROOT)
        report['original_scoring_and_control_files_equal_to_main'][relative] = source.read_bytes() == original
        assert source.read_bytes() == original, relative
    for relative in [p + '/run_task.py' for p in TASK_PACKAGES]:
        report['source_hashes'][relative] = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    report['audit_script'] = str(Path(__file__).resolve().relative_to(ROOT))
    report['audit_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['command'] = ['python', report['audit_script'], '--reference', reference, '--output', str(output)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('status','registry_task_count','task_local_persona_case_count','mock_comparison_count','mock_runs')}))


if __name__ == "__main__":
    main()
