"""Finite fail-fast generic ARCTIC retained-action native qualification.

This is engineering evidence with zero model calls, never Astra inference or
original human playback. It preserves the SHA-pinned original generic runner's
setup, family checker and initial task gate. Shared state-view priming remains
a candidate until separately qualified; this entrypoint does not authorize a
physical run or transfer acceptance from a laptop to another task family.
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


SOURCE_DRIVER_SHA256 = '6ddcde782202af9d5e5706b1ef54af43cf94dad4a4efa4391c06978117fc88e6'
SOURCE_CORE_SHA256 = '7dabcfef487aa405941601a0bb2d0f41dd68d32c17bfb60a334fbd3ea3e0b10c'


def read(path):
    return json.loads(Path(path).read_text())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_source(source, source_case, source_cli_root):
    """Recheck original local request/image/action and archived/live CLI hashes."""
    old = read(source)
    if (old.get('status') != 'MEASURED_POLICY_EPISODE' or old.get('source_replay') is not False
            or old.get('original_motion_modified') is not False
            or old.get('source_binding', {}).get('source_dataset') != 'arctic'
            or 'laptop' in old.get('task_family', '')
            or old.get('driver_sha256') != SOURCE_DRIVER_SHA256
            or old.get('dependency_sha256', {}).get('v2d_laptop_episode') != SOURCE_CORE_SHA256):
        raise ValueError('Only the explicitly frozen nonlaptop generic ARCTIC source driver/core is supported')
    if (old.get('completed_model_turns') != 12 or old.get('max_decisions') != 12
            or len(old.get('actions', [])) != 12):
        raise ValueError('Exactly twelve completed retained source actions are required')
    if old.get('provenance', {}).get('physics_hz') not in (240, 480):
        raise ValueError('Only certificate-qualified historical240/480Hz may be replayed')
    if (core.sha(source.parent/'measured_state.npz') != old['trace_sha256']
            or core.sha(source.parent/'asset_scene.usdc') != old['asset_scene_sha256']
            or core.sha(source.parent/'driver_snapshot.py') != SOURCE_DRIVER_SHA256):
        raise ValueError('Original source trace/scene/driver bytes differ')
    bindings = episode_audit(source)
    if not bindings['local_evidence_bindings_verified'] or bindings['verified_completed_turns'] != 12:
        raise ValueError('Original request/image/prompt/action/state binding is incomplete')
    retained_binding = read(source_case/'astra_binding.private.json')
    if bindings != retained_binding:
        raise ValueError('Original source binding audit does not recompute exactly')
    raw = read(source_case/'raw_cli_event_bindings.json')
    if [r['index'] for r in raw['turns']] != list(range(12)):
        raise ValueError('All twelve original raw CLI journals are required')
    actions, receipts = [], []
    for index, segment in enumerate(old['actions']):
        packet = source.parent/'policy_exchange'/f'{index:03d}'
        action, invocation, request = [read(packet/name) for name in
            ('action.json', 'invocation.json', 'request.json')]
        row, cli = raw['turns'][index], source_cli_root/f'inference_{index:03d}'
        if (action != segment['action'] or invocation.get('status') != 'INFERENCE_COMPLETE_NOT_EXECUTED'
                or invocation.get('model') != 'gpt-6-astra' or invocation.get('reasoning_effort') != 'medium'
                or invocation.get('input_sha256') != core.sha(packet/'request.json')
                or invocation.get('image_sha256') != core.sha(packet/'observation.png')
                or invocation.get('response_sha256') != core.sha(packet/'action.json')
                or request.get('decision_horizon_s') != old['horizon_s']
                or row.get('completed_turns') != 1 or row.get('no_tool_event') is not True
                or core.sha(cli/'events.jsonl') != row['events_sha256']
                or core.sha(cli/'invocation.json') != row['invocation_sha256']
                or core.sha(packet/'invocation.json') != row['invocation_sha256']):
            raise ValueError('Retained source/CLI binding differs at action '+str(index))
        actions.append(action)
        receipts.append(dict(index=index, action_sha256=core.sha(packet/'action.json'),
            request_sha256=core.sha(packet/'request.json'), image_sha256=core.sha(packet/'observation.png'),
            invocation_sha256=row['invocation_sha256'], raw_cli_events_sha256=row['events_sha256']))
    return old, actions, dict(schema='b07_generic_retained_source_binding.v1',
        original_episode_sha256=core.sha(source), original_trace_sha256=old['trace_sha256'],
        source_binding_report_sha256=core.sha(source_case/'astra_binding.private.json'),
        raw_cli_binding_report_sha256=core.sha(source_case/'raw_cli_event_bindings.json'),
        locally_rechecked_completed_turns=12, actions=receipts,
        provider_attestation='Local retained evidence only;not an independent provider attestation',
        final_acceptance_requires_rechecking_original_source_and_cli_bindings=True)


def main():
    p = argparse.ArgumentParser(add_help=False)
    for name in ('source-episode', 'source-case', 'source-cli-root', 'native-limit-certificate',
                 'native-observer', 'native-state-primer'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('expected-native-observer-sha256', 'expected-native-state-primer-sha256'):
        p.add_argument('--'+name, required=True)
    a, remaining = p.parse_known_args()
    source, source_case, source_cli_root = [x.resolve(strict=True) for x in
        (a.source_episode, a.source_case, a.source_cli_root)]
    if (core.sha(core.__file__) != SOURCE_CORE_SHA256
            or core.sha(a.native_observer) != a.expected_native_observer_sha256
            or core.sha(a.native_state_primer) != a.expected_native_state_primer_sha256):
        raise ValueError('Frozen core/native observer/shared priming fingerprint differs')
    old, actions, source_binding = verify_source(source, source_case, source_cli_root)
    for flag, expected in [('--mode', 'external'), ('--max-decisions', '12'), ('--id', str(old['id']))]:
        if flag not in remaining or remaining[remaining.index(flag)+1] != expected:
            raise ValueError('Explicit retained twelve-action generic replay required: '+flag)
    if '--horizon' not in remaining or float(remaining[remaining.index('--horizon')+1]) != old['horizon_s']:
        raise ValueError('Historical horizon must remain unchanged')
    if '--gpu' not in remaining or int(remaining[remaining.index('--gpu')+1]) not in (0, 1, 6, 7):
        raise ValueError('An explicitly authorized GPU is required even for future prepared commands')
    for name, expected in old['dependency_sha256'].items():
        module = importlib.import_module(name)
        if core.sha(module.__file__) != expected:
            raise ValueError('Historical frozen dependency differs: '+name)
    runner = load_module(source.parent/'driver_snapshot.py', 'b07_frozen_generic_family_runner')
    if runner.core is not core or old['id'] not in runner.IDS:
        raise ValueError('Generic runner/core or ID ownership differs')
    native = load_module(a.native_observer, 'b07_generic_pinned_native_observer')
    priming = load_module(a.native_state_primer, 'b07_generic_pinned_native_priming')
    # CPU preparation validates certificate structure only, not live backend.
    certificate = read(a.native_limit_certificate)
    native.validate_calibration(certificate, certificate['backend'])
    original_advance, original_publish = core.advance, core.atomic_json
    reference_archive = np.load(source.parent/'measured_state.npz', allow_pickle=False)
    reference = {key: reference_archive[key] for key in reference_archive.files}
    reference_archive.close()
    frame_count = len(reference['time_s'])
    expected_count = round((2.+12*old['horizon_s']+1.1)*old['provenance']['physics_hz'])
    if frame_count != expected_count:
        raise ValueError('Original trace does not contain complete initialization/action/terminal frames')
    frame_keys = [key for key, value in reference.items()
                  if key not in ('body_paths', 'joint_names') and len(value.shape) >= 1
                  and value.shape[0] == frame_count]
    comparison = dict(schema='b07_generic_each_record_exact_comparison.v1',
        expected_recorded_frames=frame_count, common_record_keys=frame_keys,
        compared_frames=0, first_divergence=None, full_trace_comparison_qualified=False)

    def setup(*args, **kwargs):
        c = runner.setup(*args, **kwargs)
        if (c['source_scene_sha256'] != old['source_scene_sha256']
                or core.json_hash(c['contract']) != old['contract_sha256']
                or c['source_handoff_sha256'] != old['source_handoff_sha256']
                or c['handoff'].sha256 != old['policy_handoff_sha256']
                or c.get('family') != old['task_family']):
            raise ValueError('Original generic scene/contract/source conditioning/family differs')
        iterations = old['provenance']['robot_solver_iterations']
        c.update(physics_hz=old['provenance']['physics_hz'],
            solver_position_iterations=iterations['position'], solver_velocity_iterations=iterations['velocity'])
        original_publish(c['out']/'retained_source_binding.private.json', source_binding)
        return c

    def advance(c, seconds, target):
        if not c.get('_native_observer_installed'):
            if c['trace'] or c.get('finish_controller_adapter'):
                raise RuntimeError('Generic native observer must precede all recorded frames')
            if (not np.array_equal(np.asarray(c['body_paths']), reference['body_paths'])
                    or not np.array_equal(np.asarray(c['names']), reference['joint_names'])):
                raise RuntimeError('Original body/joint ordering differs before first recorded step')
            # Reuse the exact shared priming implementation and original pinned
            # installer; do not monkeypatch the installer or duplicate priming.
            priming.install_primed_native_observer(core, c, a.native_limit_certificate, __file__,
                install_fn=native.install_native_observer)
            native_record = c['record_fn']

            def compared_record(context, command):
                index = len(context['trace'])
                if index >= frame_count:
                    raise RuntimeError('Recorded clock exceeds the original complete episode')
                native_record(context, command)
                actual = context['trace'][-1]
                for key in frame_keys:
                    expected = reference[key][index]
                    measured = np.asarray(actual[key]) if key in actual else None
                    if (measured is None or measured.dtype != np.asarray(expected).dtype
                            or not np.array_equal(measured, expected)
                            or measured.tobytes() != np.asarray(expected).tobytes()):
                        comparison['first_divergence'] = dict(frame_index=index,
                            time_s=float(actual['time_s']), key=key,
                            scope='First nonidentical common original measured array;new engineering trace retained,not trimmed')
                        raise RuntimeError(f'Original measured state differs at frame{index},key{key};stop without retry')
                comparison['compared_frames'] += 1

            c['record_fn'] = compared_record
            c['_native_observer_installed'] = True
        return original_advance(c, seconds, target)

    class FixedActions:
        def __init__(self, *args, **kwargs):
            self.calls = []
            self.index = 0

        def step(self, observation, dt):
            if self.index >= len(actions):
                raise ValueError('Retained twelve-action budget exceeded')
            action = copy.deepcopy(actions[self.index])
            self.index += 1
            return action

    def score(c):
        journal = c['finish_controller_adapter']()
        if (journal['physics_steps'] != len(c['trace']) or len(c['trace']) != frame_count
                or comparison['compared_frames'] != frame_count or comparison['first_divergence'] is not None
                or c['policy'].index != len(actions)):
            raise RuntimeError('Full generic initialization/action/terminal comparison is incomplete')
        # Crucial: preserve the original generic family checker, not laptop score.
        result = runner.score(c)
        if result != read(source.parent/'task_checker.private.json'):
            raise RuntimeError('Original generic frozen checker result differs')
        final_old, final_actions, final_binding = verify_source(source, source_case, source_cli_root)
        if source_binding != final_binding or actions != final_actions or final_old != old:
            raise RuntimeError('Original source/action/image/CLI inputs changed during engineering replay')
        comparison['full_trace_comparison_qualified'] = True
        original_publish(c['out']/'each_record_comparison.private.json', comparison)
        return result

    def publish(path, payload):
        if Path(path).name == 'episode.json':
            payload = dict(payload, scope=__doc__, mode='retained_generic_twelve_action_native_qualification',
                fresh_astra_inference=False, model_calls=0, completed_model_turns=0,
                source_model_episode=str(source), source_model_episode_sha256=source_binding['original_episode_sha256'],
                source_driver_sha256=SOURCE_DRIVER_SHA256, retained_action_count=len(actions),
                original_source_binding=source_binding, exact_record_comparison=comparison,
                shared_priming_sha256=a.expected_native_state_primer_sha256,
                native_observer_sha256=a.expected_native_observer_sha256,
                original_generic_runner_setup_score_and_initial_gate_preserved=True,
                source_human_motion_modified=False, physical_acceptance=False,
                isolated_motor_torque_measured=False, hardware_acceptance=False)
            if payload['status'] == 'MEASURED_POLICY_EPISODE':
                payload['status'] = 'MEASURED_RETAINED_ACTION_ENGINEERING_REPLAY'
            elif payload['status'] in ('WAITING_FOR_ASTRA', 'EXECUTING_ASTRA'):
                payload['status'] = 'EXECUTING_RETAINED_ACTION'
        return original_publish(path, payload)

    core.ExternalPolicy, core.advance, core.atomic_json = FixedActions, advance, publish
    sys.argv[1:] = remaining
    return core.main(setup_fn=setup, score_fn=score, allowed_ids=runner.IDS,
        post_reset_fn=runner.initial_task_gate,
        dependency_modules=('v2d_laptop_episode', 'v2d_arctic_policy_reference', 'v2d_arctic_policy_checker'),
        entrypoint_path=__file__, description=__doc__)


if __name__ == '__main__':
    raise SystemExit(main())
