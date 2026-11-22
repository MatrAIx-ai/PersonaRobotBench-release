"""Replay the first retained Astra action to diagnose numerical response.

This is a new engineering physics run with a fixed historical command. It is
not fresh Astra inference, an authored expert grasp, source-motion replay, or
evidence of model success. An optional hand-armature variant must pass a full
USD edit/revert comparison; rate, caps and all other scene properties stay bound.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import v2d_arctic_policy_episode as runner
import v2d_laptop_episode as core


def read(path):
    return json.loads(path.read_text())


def verify_armature_variant(scene, build_path, old):
    """Independently prove the candidate differs only at fourteen armatures."""
    from pxr import Usd, UsdPhysics, Sdf
    from compare_b07_usd_layers import same_layer_content
    build = read(build_path)
    parent = Path(build['parent_scene']).resolve(strict=True)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if (build_path.resolve() != scene.with_name('build.json').resolve()
            or digest(parent) != old['source_scene_sha256']
            or digest(parent) != build['parent_scene_sha256']
            or digest(scene) != build['output_scene_sha256']):
        raise ValueError('Armature variant/parent scene binding differs')
    changes = build['hand_armature_changes']
    if len(changes) != 14 or len({x['path'] for x in changes}) != 14:
        raise ValueError('Expected fourteen distinct hand joints')
    before = Usd.Stage.Open(str(parent))
    after = Usd.Stage.Open(str(scene))
    # Keep instance-prototype identities intact. Flattening a flattened asset
    # renumbers prototypes and is not an armature-only authored-layer edit.
    for stage in (before, after):
        if any(layer not in (stage.GetRootLayer(), stage.GetSessionLayer()) for layer in stage.GetUsedLayers()):
            raise ValueError('A single self-contained source layer is required')
    for x in changes:
        a, b = before.GetPrimAtPath(x['path']), after.GetPrimAtPath(x['path'])
        if (not a or not b or not a.IsA(UsdPhysics.RevoluteJoint)
                or not x['path'].startswith('/World/Robot/') or '_hand_' not in a.GetName()
                or x['new_kg_m2'] != .1):
            raise ValueError('Unsupported armature edit')
        original = a.GetAttribute('physxJoint:armature')
        authored = bool(original and original.HasAuthoredValueOpinion())
        previous = original.Get() if original else None
        changed = b.GetAttribute('physxJoint:armature')
        if (authored != x['previously_authored'] or previous != x['previous']
                or not changed or changed.GetTypeName() != Sdf.ValueTypeNames.Float
                or changed.Get() != float(np.float32(.1))):
            raise ValueError('Armature edit values differ')
        if authored:
            changed.Set(previous)
        else:
            b.RemoveProperty('physxJoint:armature')
    if not same_layer_content(before.GetRootLayer(), after.GetRootLayer()):
        raise ValueError('Scene differs beyond the declared hand armatures')
    return dict(build_sha256=digest(build_path), parent_scene_sha256=digest(parent),
                candidate_scene_sha256=digest(scene), changed_hand_joints=14,
                authored_layer_edit_revert_equal=True,
                hardware_inertia_validated=False)


def main():
    global core
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--source-episode', type=Path, required=True)
    parser.add_argument('--physics-hz', type=int, choices=(240, 480), required=True)
    parser.add_argument('--armature-build', type=Path,
        help='Explicit unaccepted scene variant; independently verifies only14 hand armatures changed')
    parser.add_argument('--armature-audit-python', type=Path,
        help='Explicit CPU Python with USD for validation before Isaac SimulationApp starts')
    parser.add_argument('--use-retained-core', action='store_true',
        help='Explicitly load the SHA-bound historical core snapshot instead of the installed core')
    args, remaining = parser.parse_known_args()
    source = args.source_episode.resolve(strict=True)
    old = read(source)
    if old['status'] != 'MEASURED_POLICY_EPISODE' or old.get('source_replay'):
        raise ValueError('A retained measured model episode is required')
    folder = source.parent
    variant = None
    if args.armature_build:
        if args.physics_hz != old['provenance'].get('physics_hz'):
            raise ValueError('Do not combine an armature experiment with a physics-rate change')
        candidate = Path(remaining[remaining.index('--scene')+1]).resolve(strict=True)
        if args.armature_audit_python:
            code = ('import json,sys;from pathlib import Path;'
                'sys.path.insert(0,sys.argv[1]);'
                'from replay_b07_first_action_diagnostic import verify_armature_variant;'
                'print(json.dumps(verify_armature_variant(Path(sys.argv[2]),Path(sys.argv[3]),json.loads(sys.argv[4]))))')
            variant = json.loads(subprocess.check_output([
                str(args.armature_audit_python.absolute()), '-c', code,
                str(Path(__file__).resolve().parent), str(candidate), str(args.armature_build),
                json.dumps({'source_scene_sha256':old['source_scene_sha256']})], text=True))
        else:
            variant = verify_armature_variant(candidate, args.armature_build, old)
    if args.use_retained_core:
        path = folder/'dependency_v2d_laptop_episode.py'
        if core.sha(path) != old['dependency_sha256']['v2d_laptop_episode']:
            raise ValueError('Retained core snapshot binding failed')
        spec = importlib.util.spec_from_file_location('b07_retained_core', path)
        retained = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(retained)
        core = retained
        sys.modules['v2d_laptop_episode'] = retained
        runner.core = retained
    action_path = folder/'policy_exchange/000/action.json'
    invocation = read(folder/'policy_exchange/000/invocation.json')
    action = read(action_path)
    if core.sha(action_path) != invocation['response_sha256'] or action != old['actions'][0]['action']:
        raise ValueError('Historical action binding failed')
    request = read(folder/'policy_exchange/000/request.json')
    if invocation.get('model') != 'gpt-6-astra' or invocation.get('reasoning_effort') != 'medium':
        raise ValueError('Retained Astra Medium receipt is required')
    for name, module in [('v2d_laptop_episode', core), ('v2d_arctic_policy_checker', sys.modules['v2d_arctic_policy_checker']),
                         ('v2d_arctic_policy_reference', sys.modules['v2d_arctic_policy_reference'])]:
        if core.sha(Path(module.__file__)) != old['dependency_sha256'][name]:
            raise ValueError('Diagnostic requires the recorded core/checker/reference: '+name)
    for flag, expected in [('--mode', 'external'), ('--max-decisions', '1'), ('--id', str(old['id']))]:
        if flag not in remaining or remaining[remaining.index(flag)+1] != expected:
            raise ValueError('Explicit one-segment diagnostic required: '+flag)
    if '--horizon' not in remaining or float(remaining[remaining.index('--horizon')+1]) != request['decision_horizon_s']:
        raise ValueError('Retain the historical decision horizon')
    original_setup = runner.setup
    original_publish = core.atomic_json

    def setup(*positional, **keywords):
        c = original_setup(*positional, **keywords)
        expected_scene = variant['candidate_scene_sha256'] if variant else old['source_scene_sha256']
        if c['source_scene_sha256'] != expected_scene or core.json_hash(c['contract']) != old['contract_sha256']:
            raise ValueError('Diagnostic source scene or frozen contract differs')
        iterations = old['provenance']['robot_solver_iterations']
        c.update(physics_hz=args.physics_hz,
            solver_position_iterations=iterations['position'], solver_velocity_iterations=iterations['velocity'])
        return c

    class FixedRetainedAction:
        def __init__(self, *unused, **options):
            self.calls = []  # No model call and no completed new model turn.
            self.steps = 0

        def step(self, observation, dt):
            if self.steps:
                raise ValueError('Only the first retained action may be replayed')
            self.steps += 1
            return json.loads(json.dumps(action))

    def publish(path, payload):
        if Path(path).name == 'episode.json':
            payload = dict(payload)
            payload.update(scope=__doc__, mode='retained_first_action_engineering_replay',
                fresh_astra_inference=False, model_calls=0, completed_model_turns=0,
                source_model_episode=str(source), source_model_episode_sha256=core.sha(source),
                source_action_sha256=core.sha(action_path), explicit_physics_hz=args.physics_hz,
                source_contract_unchanged=True, expert_control_used=False)
            if variant:
                payload['explicit_armature_variant'] = variant
            if payload['status'] == 'MEASURED_POLICY_EPISODE':
                payload['status'] = 'MEASURED_RETAINED_ACTION_ENGINEERING_REPLAY'
            elif payload['status'] in ('WAITING_FOR_ASTRA', 'EXECUTING_ASTRA'):
                payload['status'] = 'EXECUTING_RETAINED_ACTION'
        return original_publish(path, payload)

    core.ExternalPolicy = FixedRetainedAction
    core.atomic_json = publish
    sys.argv[1:] = remaining
    return core.main(setup_fn=setup, score_fn=runner.score, allowed_ids=runner.IDS,
        entrypoint_path=__file__, post_reset_fn=runner.initial_task_gate, description=__doc__,
        dependency_modules=('v2d_laptop_episode', 'v2d_arctic_policy_reference', 'v2d_arctic_policy_checker'))


if __name__ == '__main__':
    raise SystemExit(main())
