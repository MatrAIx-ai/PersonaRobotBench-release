"""Hash-bound retained sports action prefix for timestep diagnosis, zero inference.

Only the explicit timestep and initial-gate sample count change at480Hz.
The latter preserves the same half-second initialization window and thresholds.
"""
import argparse
import ast
import importlib.util
import inspect
from pathlib import Path
import sys

from audit_b07_astra_evidence import canonical, read, sha


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--source-episode', type=Path, required=True)
    p.add_argument('--retained-actions', type=int, required=True)
    p.add_argument('--physics-hz', type=int, choices=(240, 480), required=True)
    args, rest = p.parse_known_args()
    source = args.source_episode.resolve(strict=True)
    old = read(source)
    folder = source.parent
    number, count = old['id'], args.retained_actions
    if (number not in (605, 606, 607) or old['status'] != 'MEASURED_POLICY_EPISODE'
            or old.get('source_replay') or not 1 <= count <= len(old['actions'])):
        raise ValueError('Measured independent sports action prefix required')
    for flag, value in [('--id', str(number)), ('--mode', 'external'),
                        ('--max-decisions', str(count))]:
        if flag not in rest or rest[rest.index(flag)+1] != value:
            raise ValueError('Explicit prefix configuration required: '+flag)
    if float(rest[rest.index('--horizon')+1]) != old['horizon_s']:
        raise ValueError('Source decision horizon must be unchanged')
    runtime = folder/'dependency_v2d_laptop_episode.py'
    if sha(runtime) != old['dependency_sha256']['v2d_laptop_episode']:
        raise ValueError('Retained core differs')
    core = load('v2d_laptop_episode', runtime)
    for name in ('sports_object_scoring', 'v2d_sports_policy_checker'):
        file = folder/('dependency_'+name+'.py')
        if sha(file) != old['dependency_sha256'][name]:
            raise ValueError('Retained sports scorer differs: '+name)
        load(name, file)
    driver = folder/'driver_snapshot.py'
    if sha(driver) != old['driver_sha256']:
        raise ValueError('Retained sports driver differs')
    sports = load('b07_retained_sports_driver', driver)
    for name, expected in old['dependency_sha256'].items():
        if name not in sys.modules or sha(Path(sys.modules[name].__file__)) != expected:
            raise ValueError('Retained dependency differs: '+name)
    reset, gate = sports.reset, sports.initial_placement_gate
    transforms = []
    if args.physics_hz == 480:
        # Exact source substitutions; any driver evolution fails closed.
        for function, replacements in [
                (reset, [('World(physics_dt=1/240', 'World(physics_dt=1/480'),
                         ('physics_dt=1/240,record_fn', 'physics_dt=1/480,record_fn')]),
                (gate, [("rows=c['trace'][-120:]", "rows=c['trace'][-240:]"),
                        ('if len(rows)!=120:', 'if len(rows)!=240:')])]:
            text = inspect.getsource(function)
            for before, after in replacements:
                if text.count(before) != 1:
                    raise ValueError('Unexpected retained function structure')
                text = text.replace(before, after)
            # reset also stores the physics_dt used by advance/contact readback.
            if function is reset:
                if text.count('physics_dt=1/240') != 0:
                    raise ValueError('Untransformed reset timestep')
            code = compile(ast.parse(text), str(Path(__file__)), 'exec')
            exec(code, sports.__dict__)
            transforms.append(dict(function=function.__name__, substitutions=replacements))
        reset, gate = sports.reset, sports.initial_placement_gate
    actions, action_hashes = [], []
    for i in range(count):
        exchange = folder/'policy_exchange'/f'{i:03d}'
        action, receipt = read(exchange/'action.json'), read(exchange/'invocation.json')
        if (sha(exchange/'action.json') != receipt['response_sha256']
                or action != old['actions'][i]['action'] or receipt['model'] != 'gpt-6-astra'
                or receipt['reasoning_effort'] != 'medium'
                or read(exchange/'request.json')['decision_horizon_s'] != old['horizon_s']):
            raise ValueError('Source model action binding differs')
        actions.append(action)
        action_hashes.append(sha(exchange/'action.json'))
    original_setup, original_publish = sports.setup, core.atomic_json
    def setup(*positional, **keywords):
        c = original_setup(*positional, **keywords)
        if (c['source_scene_sha256'] != old['source_scene_sha256']
                or canonical(c['contract']) != old['contract_sha256']
                or c['source_handoff_sha256'] != old['source_handoff_sha256']
                or c['handoff'].sha256 != old['policy_handoff_sha256']):
            raise ValueError('Source scene/contract/handoff differs')
        return c
    class Prefix:
        def __init__(self, *unused, **options):
            self.calls, self.index = [], 0
        def step(self, observation, dt):
            if self.index >= count:
                raise ValueError('Retained prefix exhausted')
            action = actions[self.index]
            self.index += 1
            return action
    def publish(path, payload):
        if Path(path).name == 'episode.json':
            payload = dict(payload)
            payload.update(mode='retained_prefix_engineering_replay', model_calls=0,
                completed_model_turns=0, fresh_astra_inference=False,
                source_model_episode=str(source), source_model_episode_sha256=sha(source),
                retained_action_count=count, source_action_sha256s=action_hashes,
                explicit_physics_hz=args.physics_hz, exact_source_transforms=transforms,
                retained_driver_sha256=sha(driver), retained_core_sha256=sha(runtime),
                source_contract_unchanged=True, original_motion_modified=False)
            if payload['status'] == 'MEASURED_POLICY_EPISODE':
                payload['status'] = 'MEASURED_RETAINED_PREFIX_ENGINEERING_REPLAY'
            elif payload['status'] in ('WAITING_FOR_ASTRA', 'EXECUTING_ASTRA'):
                payload['status'] = 'EXECUTING_RETAINED_PREFIX'
        return original_publish(path, payload)
    core.ExternalPolicy, core.atomic_json = Prefix, publish
    sys.argv[1:] = rest
    return core.main(setup_fn=setup, score_fn=sports.score, reset_fn=reset,
        initial_gate_fn=gate, allowed_ids=(number,), entrypoint_path=__file__,
        dependency_modules=('v2d_laptop_episode', 'v2d_sports_policy_checker', 'sports_object_scoring'),
        description=__doc__)


if __name__ == '__main__':
    raise SystemExit(main())
