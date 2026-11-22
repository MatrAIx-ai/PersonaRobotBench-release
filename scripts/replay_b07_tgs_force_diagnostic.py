"""Test the documented TGS external-force iteration option on the fixed action.

Derives an isolated candidate core from the SHA-bound retained core. The only
inserted physics code authors one scene flag before World construction. Native
drive parameters, targets, source geometry and frozen thresholds are retained.
Production core is untouched. No fresh model inference or expert grasp.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import v2d_laptop_episode as original_core
import v2d_arctic_policy_episode as runner


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--source-episode', type=Path, required=True)
    parser.add_argument('--force-every-iteration', choices=('off', 'on'), required=True)
    args, remaining = parser.parse_known_args()
    source = args.source_episode.resolve(strict=True)
    old = json.loads(source.read_text())
    if old['id'] != 456 or old['status'] != 'MEASURED_POLICY_EPISODE':
        raise ValueError('Only the verified 456 source episode is supported')
    if old['provenance'].get('physics_hz') != 240:
        raise ValueError('This fixed-rate diagnostic requires the historical 240Hz source; do not silently change a later native episode rate')
    retained_core = source.parent/'dependency_v2d_laptop_episode.py'
    raw = retained_core.read_bytes()
    if original_core.sha(retained_core) != old['dependency_sha256']['v2d_laptop_episode']:
        raise ValueError('Retained core binding failed')
    line = b"    world=World(physics_dt=c['physics_dt'],rendering_dt=1/60,physics_prim_path=scenes[0],device='cpu')"
    newline = b'\r\n' if b'\r\n' in raw else b'\n'
    insertion = newline.join(s.encode() for s in [
        "    scene_api=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(scenes[0]))",
        "    c['_tgs_external_force_flag_before']=scene_api.GetEnableExternalForcesEveryIterationAttr().Get()",
        "    scene_api.CreateEnableExternalForcesEveryIterationAttr().Set(c['tgs_external_force_flag'])",
        "    c['_tgs_external_force_flag_authored']=scene_api.GetEnableExternalForcesEveryIterationAttr().Get()",
    ])+newline
    if raw.count(line) != 1:
        raise ValueError('Unexpected retained core; refuse an ambiguous patch')
    candidate_bytes = raw.replace(line, insertion+line)
    if candidate_bytes.replace(insertion+line, line) != raw:
        raise ValueError('Candidate patch is not exactly reversible')
    for flag, value in [('--id','456'), ('--mode','external'), ('--max-decisions','1'), ('--horizon','3')]:
        if flag not in remaining or remaining[remaining.index(flag)+1] != value:
            raise ValueError('Explicit frozen one-segment replay required: '+flag)
    output = Path(remaining[remaining.index('--output')+1]).resolve()
    runtime = output.with_name(output.name+'_candidate_runtime')
    runtime.mkdir(exist_ok=False)
    candidate_file = runtime/'v2d_laptop_episode.py'
    candidate_file.write_bytes(candidate_bytes)
    spec = importlib.util.spec_from_file_location('b07_tgs_candidate_core', candidate_file)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    sys.modules['v2d_laptop_episode'] = core
    runner.core = core
    action_file = source.parent/'policy_exchange/000/action.json'
    action = json.loads(action_file.read_text())
    receipt = json.loads((source.parent/'policy_exchange/000/invocation.json').read_text())
    if action != old['actions'][0]['action'] or original_core.sha(action_file) != receipt['response_sha256']:
        raise ValueError('Retained first action binding failed')
    if receipt['model'] != 'gpt-6-astra' or receipt['reasoning_effort'] != 'medium':
        raise ValueError('Expected original Astra Medium action')
    for name in ['v2d_arctic_policy_checker', 'v2d_arctic_policy_reference']:
        if core.sha(Path(sys.modules[name].__file__)) != old['dependency_sha256'][name]:
            raise ValueError('Checker/reference changed: '+name)
    original_setup = runner.setup
    publish_original = core.atomic_json
    enabled = args.force_every_iteration == 'on'

    def setup(*positional, **keywords):
        c = original_setup(*positional, **keywords)
        if c['source_scene_sha256'] != old['source_scene_sha256'] or core.json_hash(c['contract']) != old['contract_sha256']:
            raise ValueError('Scene or frozen contract changed')
        iterations = old['provenance']['robot_solver_iterations']
        c.update(physics_hz=240, solver_position_iterations=iterations['position'],
            solver_velocity_iterations=iterations['velocity'], tgs_external_force_flag=enabled)
        manifest = dict(schema='b07_exact_tgs_scene_flag_patch.v1', source_core_sha256=core.sha(retained_core),
            candidate_core_sha256=core.sha(candidate_file), insertion_utf8=insertion.decode(),
            exact_reversible_single_insertion=True, flag='physxScene:enableExternalForcesEveryIteration',
            requested_value=enabled, scope=__doc__, reference='https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/simulation_control/simulation_control.html#physics-solver')
        core.atomic_json(c['out']/'core_candidate_patch.json', manifest)
        return c

    def reset(c):
        core.reset(c)
        from pxr import PhysxSchema, UsdPhysics
        scene = next(p for p in c['stage'].Traverse() if p.IsA(UsdPhysics.Scene))
        api = PhysxSchema.PhysxSceneAPI(scene)
        actual = api.GetEnableExternalForcesEveryIterationAttr().Get()
        if actual is not enabled:
            raise ValueError('Scene flag readback differs')
        c['provenance']['tgs_external_force_iteration_diagnostic'] = dict(
            flag_before=c['_tgs_external_force_flag_before'], flag_before_world=c['_tgs_external_force_flag_authored'],
            flag_after_reset=actual, requested=enabled,
            patch_sha256=core.sha(c['out']/'core_candidate_patch.json'))

    class FixedAction:
        def __init__(self, *unused, **options):
            self.calls = []
            self.steps = 0

        def step(self, observation, dt):
            if self.steps:
                raise ValueError('Only one retained action is allowed')
            self.steps += 1
            return json.loads(json.dumps(action))

    def publish(path, payload):
        if Path(path).name == 'episode.json':
            payload = dict(payload)
            payload.update(scope=__doc__, mode='retained_first_action_tgs_flag_diagnostic',
                fresh_astra_inference=False, model_calls=0, completed_model_turns=0,
                source_model_episode=str(source), source_model_episode_sha256=core.sha(source),
                source_action_sha256=core.sha(action_file), explicit_physics_hz=240,
                requested_external_forces_every_iteration=enabled, expert_control_used=False)
            if payload['status'] == 'MEASURED_POLICY_EPISODE':
                payload['status'] = 'MEASURED_RETAINED_ACTION_ENGINEERING_REPLAY'
            elif payload['status'] in ('WAITING_FOR_ASTRA', 'EXECUTING_ASTRA'):
                payload['status'] = 'EXECUTING_RETAINED_ACTION'
        return publish_original(path, payload)

    core.atomic_json = publish
    core.ExternalPolicy = FixedAction
    sys.argv[1:] = remaining
    return core.main(setup_fn=setup, score_fn=runner.score, allowed_ids=runner.IDS,
        entrypoint_path=__file__, reset_fn=reset, post_reset_fn=runner.initial_task_gate,
        description=__doc__, dependency_modules=('v2d_laptop_episode','v2d_arctic_policy_reference','v2d_arctic_policy_checker'))


if __name__ == '__main__':
    raise SystemExit(main())
