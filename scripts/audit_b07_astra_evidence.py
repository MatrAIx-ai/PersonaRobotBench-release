"""Reconcile retained Astra receipts, action logs and measured commands; no inference.

This verifies local evidence bindings, not provider-side attestation, physical
quality, task success, replay clarity, or delivery completion. Private reports
contain paths and scalar discrepancies, never public prompts or profile text.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def episode_audit(path):
    e = read(path)
    folder = path.parent
    result = dict(id=e['id'], episode=str(path), episode_sha256=sha(path),
        driver_sha256=e.get('driver_sha256'), source_scene_sha256=e.get('source_scene_sha256'),
        reported_task=e.get('task_status'), reported_physical=e.get('physical_quality'),
        reported_persona=e.get('persona_status'), failures=[], turns=[], versions={})
    failures = result['failures']
    files = [('driver', 'driver_snapshot.py', 'driver_sha256', False),
        ('scene', 'asset_scene.usdc', 'asset_scene_sha256', False),
        ('trace', 'measured_state.npz', 'trace_sha256', False),
        ('contract', 'frozen_contract.json', 'contract_sha256', True),
        ('policy_handoff', 'policy_handoff.private.json', 'policy_handoff_sha256', True)]
    for name, filename, key, is_json in files:
        p = folder / filename
        actual = (canonical(read(p)) if is_json else sha(p)) if p.is_file() else None
        ok = actual is not None and actual == e.get(key)
        result['versions'][name] = ok
        if not ok:
            failures.append('version_binding:' + name)
    for name, expected in e.get('dependency_sha256', {}).items():
        p = folder / ('dependency_' + name.replace('.', '_') + '.py')
        ok = p.is_file() and sha(p) == expected
        result['versions'][name] = ok
        if not ok:
            failures.append('version_binding:' + name)
    spec = importlib.util.spec_from_file_location('retained_astra', folder/'dependency_persona_bridge_astra.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with np.load(folder/'measured_state.npz', allow_pickle=False) as z:
        times = z['time_s']
        q = z['joint_position_rad']
        commands = z['commanded_joint_position_rad']
        names = list(map(str, z['joint_names']))
        result['measured_joint_state_finite'] = bool(np.isfinite(q).all())
        if not result['measured_joint_state_finite']:
            failures.append('nonfinite_measured_joint_state')
        actions = e.get('actions', [])
        exchanges = sorted((folder/'policy_exchange').glob('*/invocation.json'))
        for index, invocation in enumerate(exchanges):
            d = invocation.parent
            receipt = read(invocation)
            r = dict(index=d.name, issues=[], completed_turns=receipt.get('completed_model_turns', 0),
                raw_cli_journal_present=(d/'events.jsonl').is_file())
            issues = r['issues']
            request = read(d/'request.json')
            action = read(d/'action.json') if (d/'action.json').is_file() else None
            try:
                module.validate_action(action, request['metadata']['controlled_joint_names'])
                r['action_schema_and_controlled_joints_valid'] = True
            except ValueError:
                r['action_schema_and_controlled_joints_valid'] = False
                issues.append('model_action_protocol')
            command = receipt.get('command', [])
            for key, filename in [('input_sha256', 'request.json'), ('image_sha256', 'observation.png'),
                                  ('response_sha256', 'action.json')]:
                p = d/filename
                if not p.is_file() or sha(p) != receipt.get(key):
                    issues.append(key)
            if not (receipt.get('model') == 'gpt-6-astra' and receipt.get('reasoning_effort') == 'medium'
                    and '-m' in command and command[command.index('-m')+1] == 'gpt-6-astra'
                    and 'model_reasoning_effort="medium"' in command
                    and receipt.get('returncode') == 0 and receipt.get('completed_model_turns') == 1
                    and receipt.get('status') == 'INFERENCE_COMPLETE_NOT_EXECUTED'):
                issues.append('medium_inference_receipt')
            public = module.prepare_public_input(**request)
            # atomic_json uses two-space indentation and a trailing newline.
            public_text = json.dumps(public, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
            # The relay ran on Windows: text-mode atomic_json writes CRLF.
            # Try only the two platform encodings of the same exact payload.
            r['public_input_serialization'] = next((name for name, payload in
                [('LF', public_text), ('CRLF', public_text.replace('\n', '\r\n'))]
                if hashlib.sha256(payload.encode()).hexdigest() == receipt.get('public_input_sha256')), None)
            r['public_input_hash_matches_retained_dependency'] = r['public_input_serialization'] is not None
            if not r['public_input_hash_matches_retained_dependency']:
                issues.append('public_input_reconstruction')
            body = module.build_request_body(public, (d/'observation.png').read_bytes(), reasoning_effort='medium')
            prompt = (body['input'][0]['content'][0]['text']+
                '\nUse only the attached image and following public sensor JSON. '
                'Do not use tools, read other files or inspect the machine. '
                'Return only the requested joint-action JSON. No task outcome is given.\n'+
                json.dumps(public, ensure_ascii=False, allow_nan=False))
            if hashlib.sha256(prompt.encode()).hexdigest() != receipt.get('prompt_sha256'):
                issues.append('prompt_reconstruction')
            if index >= len(actions):
                issues.append('no_executed_action_segment')
            else:
                segment = actions[index]
                if action != segment['action']:
                    issues.append('action_log_binding')
                start, end = segment['start_s'], segment['end_s']
                if abs(request['time_s']-start) > 1e-6 or abs(request['decision_horizon_s']-(end-start)) > 1e-5:
                    issues.append('action_time_binding')
                before = int(np.argmin(abs(times-start)))
                state = request['robot_state']
                request_q = np.array(state['joint_positions_rad'])
                if state['joint_names'] != names or abs(times[before]-start) > 1e-6 or not np.allclose(request_q, q[before], atol=1e-7, rtol=0):
                    issues.append('request_measured_joint_state_binding')
                indices = np.flatnonzero((times > start+1e-7) & (times <= end+1e-7))
                target = commands[before].copy()
                limits = np.asarray(e['joint_limits_rad'])
                for item in action['joint_targets_rad']:
                    joint = item['joint']; j = names.index(joint); value = item['position_rad']
                    if not limits[j, 0] <= value <= limits[j, 1]:
                        issues.append('target_outside_recorded_native_joint_limits')
                    advertised = request['metadata']['joint_limits_rad'][joint]
                    if list(limits[j]) != advertised:
                        issues.append('advertised_native_joint_limit_binding')
                    rate = request['metadata'].get('joint_target_rate_limits_rad_s', {}).get(joint)
                    if rate is None or abs(value-target[j]) > request['decision_horizon_s']*rate+1e-6:
                        issues.append('target_rate_contract')
                    target[j] = value
                r['native_target_and_rate_contract_valid'] = not any(s in issues for s in
                    ['target_outside_recorded_native_joint_limits', 'advertised_native_joint_limit_binding', 'target_rate_contract'])
                selected = [j for j, name in enumerate(names) if not (
                    request.get('base_controller') == 'imu_ankle_feedback' and '_ankle_' in name)]
                if len(indices):
                    ramp = commands[before] + (target-commands[before])*np.arange(1, len(indices)+1)[:, None]/len(indices)
                    error = float(np.max(abs(commands[indices][:, selected]-ramp[:, selected])))
                    r['command_ramp_max_abs_error_rad'] = error
                    if error > 1e-6:
                        issues.append('command_ramp_binding')
                else:
                    issues.append('no_measured_segment_frames')
            result['turns'].append(r)
        if len(exchanges) != e.get('model_calls') or sum(r['completed_turns'] for r in result['turns']) != e.get('completed_model_turns'):
            failures.append('episode_call_count_binding')
        if len(actions) != e.get('executed_action_segments') or len(actions) != len(exchanges):
            failures.append('episode_segment_count_binding')
    result['verified_completed_turns'] = sum(r['completed_turns'] for r in result['turns'] if not r['issues'])
    result['local_evidence_bindings_verified'] = not failures and all(not r['issues'] for r in result['turns'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inventory', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    rows = read(a.inventory)
    episodes = []
    for row in rows:
        for item in row['actual_model_episode_metadata']:
            path = next(Path(s) for s in item['paths'] if Path(s).is_file())
            try:
                episodes.append(episode_audit(path))
            except Exception as error:
                episodes.append(dict(id=row['id'], episode=str(path), local_evidence_bindings_verified=False,
                    failures=[f'{type(error).__name__}: {error}'], turns=[]))
    per_id = [dict(id=r['id'], episodes=sum(e['id'] == r['id'] for e in episodes),
        locally_verified_episodes=sum(e['id'] == r['id'] and e['local_evidence_bindings_verified'] for e in episodes),
        physical_and_failure_attribution='PENDING', clear_replay_review='PENDING', delivery_complete=None) for r in rows]
    summary = dict(schema='b07_retained_astra_binding_audit.v1', inventory_sha256=sha(a.inventory),
        auditor_sha256=sha(Path(__file__)), episodes=len(episodes),
        locally_verified_episodes=sum(e['local_evidence_bindings_verified'] for e in episodes),
        ids_with_locally_verified_episode=sum(r['locally_verified_episodes'] > 0 for r in per_id),
        verified_completed_turns=sum(e.get('verified_completed_turns', 0) for e in episodes),
        episode_issues=dict(Counter(s for e in episodes for s in e['failures'])),
        turn_issues=dict(Counter(s for e in episodes for t in e['turns'] for s in t['issues'])),
        raw_cli_journals_present=sum(t['raw_cli_journal_present'] for e in episodes for t in e['turns']),
        limitations=['Local receipts are not independent provider-side attestations.',
            'Joint command reconstruction excludes the four declared IMU feedback ankle targets.',
            'Command bindings do not establish motor tracking, physical quality, or task success.',
            'Current runtime equivalence, engineering/model attribution and replay clarity remain pending.'],
        new_model_calls=0, new_physics_steps=0, git_push=False, assignment_writeback=False)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, value in [('summary.json', summary), ('episodes.private.json', episodes), ('per_id.json', per_id)]:
        (a.output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    with (a.output/'per_id.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(per_id[0])); writer.writeheader(); writer.writerows(per_id)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
