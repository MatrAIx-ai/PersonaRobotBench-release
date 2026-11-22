"""Prospective RGB-observed native physical controls, zero model inference.

Both roles create independent new engineering physics data. Positive means an
idle candidate, not a promised PASS; negative means a retained-action candidate,
not a promised FAIL. No historical trace equivalence, old geometry/SAT transfer,
source-human playback, hardware validity or final physical acceptance is claimed.
Actual runs require a separate approved plan; preparation uses --prepare-only.
"""
import argparse
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import v2d_laptop_episode as core
from audit_b07_astra_evidence import episode_audit


CORE_SHA = '7dabcfef487aa405941601a0bb2d0f41dd68d32c17bfb60a334fbd3ea3e0b10c'
LAPTOP_RATE_SHA = '656347655c65fcd88fec436c1e748b572c4336191e9cc25e7d8d076c40dfd311'
GENERIC_SHA = '6ddcde782202af9d5e5706b1ef54af43cf94dad4a4efa4391c06978117fc88e6'


def read(path):
    return json.loads(Path(path).read_text())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def verify_source(source, source_case, cli_root):
    """Verify original evidence; none of its physical outcomes grade controls."""
    e = read(source)
    if (e.get('status') != 'MEASURED_POLICY_EPISODE' or e.get('source_replay') is not False
            or e.get('original_motion_modified') is not False
            or e.get('source_binding', {}).get('source_dataset') != 'arctic'
            or e.get('driver_sha256') not in (LAPTOP_RATE_SHA, GENERIC_SHA)
            or e.get('dependency_sha256', {}).get('v2d_laptop_episode') != CORE_SHA
            or e.get('provenance', {}).get('physics_hz') not in (240, 480)
            or e.get('completed_model_turns') != 12 or e.get('max_decisions') != 12
            or len(e.get('actions', [])) != 12):
        raise ValueError('Only the reviewed original twelve-action ARCTIC rate/generic driver versions are supported')
    if (core.sha(source.parent/'driver_snapshot.py') != e['driver_sha256']
            or core.sha(source.parent/'measured_state.npz') != e['trace_sha256']
            or core.sha(source.parent/'asset_scene.usdc') != e['asset_scene_sha256']):
        raise ValueError('Original source metadata, scene or measured trace bytes differ')
    binding = episode_audit(source)
    if (binding != read(source_case/'astra_binding.private.json')
            or not binding['local_evidence_bindings_verified'] or binding['verified_completed_turns'] != 12):
        raise ValueError('Original source input/image/prompt/action/state audit is not verified')
    raw = read(source_case/'raw_cli_event_bindings.json')
    if [r['index'] for r in raw['turns']] != list(range(12)):
        raise ValueError('Twelve original raw CLI bindings are required')
    receipts, actions = [], []
    for i, segment in enumerate(e['actions']):
        folder = source.parent/'policy_exchange'/f'{i:03d}'
        action, invocation, request = [read(folder/name) for name in
            ('action.json', 'invocation.json', 'request.json')]
        row, cli = raw['turns'][i], cli_root/f'inference_{i:03d}'
        if (action != segment['action'] or invocation.get('status') != 'INFERENCE_COMPLETE_NOT_EXECUTED'
                or invocation.get('model') != 'gpt-6-astra' or invocation.get('reasoning_effort') != 'medium'
                or invocation.get('input_sha256') != core.sha(folder/'request.json')
                or invocation.get('image_sha256') != core.sha(folder/'observation.png')
                or invocation.get('response_sha256') != core.sha(folder/'action.json')
                or request.get('decision_horizon_s') != e['horizon_s']
                or row.get('completed_turns') != 1 or row.get('no_tool_event') is not True
                or core.sha(cli/'events.jsonl') != row['events_sha256']
                or core.sha(cli/'invocation.json') != row['invocation_sha256']
                or core.sha(folder/'invocation.json') != row['invocation_sha256']):
            raise ValueError('Original source action/image/CLI provenance differs at '+str(i))
        actions.append(action)
        receipts.append(dict(index=i, action_sha256=core.sha(folder/'action.json'),
            request_sha256=core.sha(folder/'request.json'), image_sha256=core.sha(folder/'observation.png'),
            invocation_sha256=row['invocation_sha256'], raw_cli_events_sha256=row['events_sha256']))
    return e, actions, dict(schema='b07_prospective_control_original_binding.v1',
        original_episode_sha256=core.sha(source), original_trace_sha256=e['trace_sha256'],
        original_binding_report_sha256=core.sha(source_case/'astra_binding.private.json'),
        original_cli_binding_report_sha256=core.sha(source_case/'raw_cli_event_bindings.json'),
        original_locally_verified_model_turns=12, original_action_bindings=receipts,
        acceptance_scope='Original action provenance only;none of its world/SAT/physical outcomes is a new-control assessment.')


def original_configuration(driver, old, remaining):
    """Retain the actual original driver configuration without running physics."""
    if old['driver_sha256'] == GENERIC_SHA:
        return dict(setup_fn=driver.setup, score_fn=driver.score, allowed_ids=driver.IDS,
            post_reset_fn=driver.initial_task_gate,
            dependency_modules=('v2d_laptop_episode', 'v2d_arctic_policy_reference', 'v2d_arctic_policy_checker'))
    # The original rate driver defines setup inside main. Capture its actual
    # core.main arguments rather than writing a second imitation of that setup.
    saved_main, saved_argv = core.main, list(sys.argv)
    core.main = lambda **options: options
    sys.argv = [str(driver.__file__), '--physics-hz', str(old['provenance']['physics_hz']),
                '--expected-core-sha256', CORE_SHA, *remaining]
    try:
        options = driver.main()
    finally:
        core.main, sys.argv = saved_main, saved_argv
    if not isinstance(options, dict) or not callable(options.get('setup_fn')) or options.get('score_fn') is not core.score:
        raise ValueError('Original laptop rate-driver configuration could not be captured exactly')
    return options


def home_idle_action(c):
    """Repeat valid original home targets without policy target changes.

    The frozen action ABI forbids an empty target list. Existing IMU feedback
    retains control of excluded ankle joints and is not disabled by this helper.
    """
    if not np.array_equal(c['target'], c['home']):
        raise RuntimeError('Idle target changed away from the original home configuration')
    return dict(observation_summary='Authored RGB-observed idle engineering control;no model inference.',
        intent='Retain original initialized home targets;unchanged native IMU ankle feedback remains active.',
        joint_targets_rad=[dict(joint=name, position_rad=float(c['home'][c['names'].index(name)]))
                           for name in c['controlled']], done=False)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--control-role', choices=('positive', 'negative'), required=True)
    for name in ('source-episode', 'source-case', 'source-cli-root', 'native-limit-certificate',
                 'native-observer', 'native-state-primer'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('expected-native-observer-sha256', 'expected-native-state-primer-sha256'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--physics-hz', type=int)
    p.add_argument('--expected-core-sha256')
    a, remaining = p.parse_known_args()
    source, source_case, cli_root = [x.resolve(strict=True) for x in
        (a.source_episode, a.source_case, a.source_cli_root)]
    if (core.sha(core.__file__) != CORE_SHA
            or core.sha(a.native_observer) != a.expected_native_observer_sha256
            or core.sha(a.native_state_primer) != a.expected_native_state_primer_sha256):
        raise ValueError('Pinned core/native installer/shared primer differs')
    old, retained_actions, source_binding = verify_source(source, source_case, cli_root)
    if ((a.physics_hz is not None and a.physics_hz != old['provenance']['physics_hz'])
            or (a.expected_core_sha256 is not None and a.expected_core_sha256 != CORE_SHA)):
        raise ValueError('Original source driver rate/core flags differ')
    for flag, expected in [('--mode', 'external'), ('--id', str(old['id'])), ('--max-decisions', '12')]:
        if flag not in remaining or remaining[remaining.index(flag)+1] != expected:
            raise ValueError('Explicit twelve-observation control binding required: '+flag)
    if '--horizon' not in remaining or float(remaining[remaining.index('--horizon')+1]) != old['horizon_s']:
        raise ValueError('Original source decision horizon must remain unchanged')
    if '--gpu' not in remaining or int(remaining[remaining.index('--gpu')+1]) not in (0, 1, 6, 7):
        raise ValueError('Explicit authorized GPU selection is required')
    for name, digest in old['dependency_sha256'].items():
        value = importlib.import_module(name)
        if core.sha(value.__file__) != digest:
            raise ValueError('Original frozen dependency differs: '+name)
    driver = load_module(source.parent/'driver_snapshot.py', 'b07_prospective_original_driver')
    if driver.core is not core:
        raise ValueError('Original driver imported another core instance')
    original = original_configuration(driver, old, remaining)
    native = load_module(a.native_observer, 'b07_prospective_pinned_native_installer')
    primer = load_module(a.native_state_primer, 'b07_prospective_pinned_shared_primer')
    certificate = read(a.native_limit_certificate)
    native.validate_calibration(certificate, certificate['backend'])
    expected_frames = round((2.+12*old['horizon_s']+1.1)*old['provenance']['physics_hz'])
    advance_original, publish_original = core.advance, core.atomic_json
    active, observations = {}, []
    role = a.control_role+'_candidate'

    def setup(*args, **kwargs):
        c = original['setup_fn'](*args, **kwargs)
        if (c['source_scene_sha256'] != old['source_scene_sha256']
                or core.json_hash(c['contract']) != old['contract_sha256']
                or c['source_handoff_sha256'] != old['source_handoff_sha256']
                or c['handoff'].sha256 != old['policy_handoff_sha256']):
            raise ValueError('Original scene/contract/source and policy handoff must remain unchanged')
        iterations = old['provenance']['robot_solver_iterations']
        c.update(physics_hz=old['provenance']['physics_hz'],
            solver_position_iterations=iterations['position'], solver_velocity_iterations=iterations['velocity'])
        active['context'] = c
        publish_original(c['out']/'original_control_source_binding.private.json', source_binding)
        return c

    def advance(c, seconds, target):
        if not c.get('_native_observer_installed'):
            if c['trace'] or c.get('finish_controller_adapter'):
                raise RuntimeError('Shared primed native observation must precede every recorded frame')
            primer.install_primed_native_observer(core, c, a.native_limit_certificate, __file__,
                install_fn=native.install_native_observer)
            c['_native_observer_installed'] = True
        return advance_original(c, seconds, target)

    class EngineeringControl:
        def __init__(self, *args, **kwargs):
            self.calls = []
            self.index = 0

        def step(self, observation, dt):
            from PIL import Image
            c = active['context']
            if self.index >= 12:
                raise RuntimeError('Exactly twelve observed engineering segments are allowed')
            folder = c['out']/'control_observations'/f'{self.index:03d}'
            folder.mkdir(parents=True, exist_ok=False)
            rgb = np.asarray(observation['cameras']['head'], dtype=np.uint8)
            if rgb.shape != (480, 640, 3):
                raise RuntimeError('Measured control RGB shape differs')
            Image.fromarray(rgb).save(folder/'observation.png')
            publish_original(folder/'robot_proprioception.private.json', observation['robot'])
            if a.control_role == 'positive':
                action = home_idle_action(c)
            else:
                action = copy.deepcopy(retained_actions[self.index])
            publish_original(folder/'engineering_action.private.json', action)
            observations.append(dict(index=self.index, time_s=float(observation['time_s']),
                image_sha256=core.sha(folder/'observation.png'),
                proprioception_sha256=core.sha(folder/'robot_proprioception.private.json'),
                action_sha256=core.sha(folder/'engineering_action.private.json')))
            self.index += 1
            return action

    def score(c):
        journal = c['finish_controller_adapter']()
        if (journal['physics_steps'] != len(c['trace']) or len(c['trace']) != expected_frames
                or c['policy'].index != 12 or len(observations) != 12 or len(c['action_log']) != 12):
            raise RuntimeError('Complete new initialization,12 RGB-observed segments and terminal hold are required')
        # Score the new control trace with its original family checker. The old
        # trace/score/world/SAT is never used as a new-control acceptance oracle.
        result = original['score_fn'](c)
        final_old, final_actions, final_binding = verify_source(source, source_case, cli_root)
        if old != final_old or retained_actions != final_actions or source_binding != final_binding:
            raise RuntimeError('Original action/image/CLI provenance changed during the new control')
        publish_original(c['out']/'control_observation_bindings.private.json', observations)
        return result

    def publish(path, payload):
        if Path(path).name == 'episode.json':
            c = active.get('context', {})
            payload = dict(payload, scope=__doc__, episode_kind='ENGINEERING_CONTROL',
                mode='prospective_native_rgb_observed_control', control_role=role,
                control_method='rgb_observed_home_idle' if a.control_role == 'positive' else 'retained_twelve_action_candidate',
                fresh_astra_inference=False, model_calls=0, completed_model_turns=0,
                new_model_calls=0, engineering_physics_frames=len(c.get('trace', [])),
                expected_recorded_physics_frames=expected_frames,
                source_model_episode=str(source), source_model_episode_sha256=source_binding['original_episode_sha256'],
                original_driver_sha256=old['driver_sha256'], original_source_binding=source_binding,
                native_observer_sha256=a.expected_native_observer_sha256,
                shared_state_primer_sha256=a.expected_native_state_primer_sha256,
                rgb_observations_recorded=len(observations), expected_observations=12,
                independent_new_control_data=True, historical_trace_equivalence_claimed=False,
                historical_world_or_sat_used_for_new_control_acceptance=False,
                positive_pass_or_negative_failure_assumed=False,
                source_human_motion_modified=False, source_human_playback=False,
                physical_acceptance=False, hardware_acceptance=False, isolated_motor_torque_measured=False,
                required_followup=['Full-recorded-frame velocity and joint-range audit',
                    'New-control complete world geometry and actual peak validation',
                    'Clear measured replay and actual visual review',
                    'Independent matched-control assessment and final main review'])
            if payload['status'] == 'MEASURED_POLICY_EPISODE':
                payload['status'] = 'MEASURED_ENGINEERING_CONTROL'
            elif payload['status'] in ('WAITING_FOR_ASTRA', 'EXECUTING_ASTRA'):
                payload['status'] = 'EXECUTING_ENGINEERING_CONTROL'
        return publish_original(path, payload)

    core.ExternalPolicy, core.advance, core.atomic_json = EngineeringControl, advance, publish
    sys.argv[1:] = remaining
    try:
        code = core.main(setup_fn=setup, score_fn=score,
            allowed_ids=original.get('allowed_ids', core.LAPTOP_USE_IDS),
            post_reset_fn=original.get('post_reset_fn'),
            dependency_modules=original.get('dependency_modules', ()),
            entrypoint_path=__file__, description=__doc__)
    except SystemExit as exit_status:
        code = exit_status.code or 0
    output = Path(remaining[remaining.index('--output')+1])
    terminal = read(output/'episode.json')
    if '--prepare-only' in remaining:
        if terminal.get('status') != 'PREPARED_NOT_EXECUTED' or terminal.get('engineering_physics_frames') != 0:
            raise RuntimeError('CPU preparation did not produce a clean unexecuted engineering-control record')
    else:
        # Some SDK close paths can turn an exception into process exit0. Inspect
        # actual evidence status; a successful return code alone is insufficient.
        if (terminal.get('status') != 'MEASURED_ENGINEERING_CONTROL'
                or terminal.get('episode_kind') != 'ENGINEERING_CONTROL'
                or terminal.get('control_role') != role or terminal.get('new_model_calls') != 0
                or terminal.get('engineering_physics_frames') != expected_frames
                or terminal.get('rgb_observations_recorded') != 12
                or read(output/'bounded_native_actuation.json').get('status') != 'BOUNDED_NATIVE_ACTUATION_VERIFIED'):
            raise RuntimeError('Engineering-control evidence is incomplete;SDK exit0 is not acceptance')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
