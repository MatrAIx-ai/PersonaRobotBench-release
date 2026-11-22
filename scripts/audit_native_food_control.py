"""Independent native peeler diagnostics; never changes original task scores.

These checks qualify an authored mounted-tool control, not human fidelity,
source persona, food realism, free-standing balance or grasp acquisition.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from food_fullrate_trace import audit_episode


def read(path):
    return json.loads(Path(path).read_text())


def contact_role(pair):
    robot = any(p.startswith('/World/Robot/') for p in pair)
    blade = '/World/ToolRobot/wrist/blade' in pair
    support = any(p.startswith(('/World/Supports/', '/World/Workholding/',
                               '/World/Objects/cutting_board/', '/World/Objects/food_core/')) for p in pair)
    skin = next((p.split('/')[3] for p in pair if p.startswith('/World/Objects/peel_strip_')), None)
    return robot, blade, support, skin


def score_mechanism(report, contacts, breaks, limits):
    """Separate physical mechanism evidence from the retained goal checker."""
    paths = report['native_g1_control']['paths']
    endpoints = [p['measured_endpoint'] for p in paths]
    if not endpoints:
        raise ValueError('Missing native endpoint tracking measurements')
    errors = [float(e[k]) for e in endpoints for k in ('position_error_m', 'rotation_error_rad')]
    if not all(math.isfinite(x) and x >= 0 for x in errors):
        raise ValueError('Invalid native endpoint tracking measurements')
    broken_at = {}
    for row in breaks:
        if '/MaterialBonds/peel_' in row['path']:
            name = 'peel_strip_'+row['path'].rsplit('_', 1)[1]
            broken_at[name] = min(broken_at.get(name, math.inf), row['t'])
    peaks = dict(robot_core_or_support_N=0., robot_attached_skin_N=0.,
                 tool_workholding_N=0., blade_core_N=0., blade_skin_N=0.)
    for row in contacts:
        force = float(row['force_N'])
        if not math.isfinite(force) or force < 0:
            raise ValueError('Invalid raw contact force')
        pair = row['colliders']
        robot, blade, support, skin = contact_role(pair)
        if robot and support:
            peaks['robot_core_or_support_N'] = max(peaks['robot_core_or_support_N'], force)
        if robot and skin and row['t'] <= broken_at.get(skin, math.inf):
            peaks['robot_attached_skin_N'] = max(peaks['robot_attached_skin_N'], force)
        if blade and any(p.startswith('/World/Workholding/') for p in pair):
            peaks['tool_workholding_N'] = max(peaks['tool_workholding_N'], force)
        if blade and any(p.startswith('/World/Objects/food_core/') for p in pair):
            peaks['blade_core_N'] = max(peaks['blade_core_N'], force)
        if blade and skin:
            peaks['blade_skin_N'] = max(peaks['blade_skin_N'], force)
    position = max(e['position_error_m'] for e in endpoints)
    rotation = max(e['rotation_error_rad'] for e in endpoints)
    goal = report['task_checker']['outcome']
    if goal not in ('PASS', 'FAIL'):
        raise ValueError('Missing original task outcome')
    checks = dict(native_tracking_position=position <= limits['max_endpoint_position_error_m'],
        native_tracking_rotation=rotation <= limits['max_endpoint_rotation_error_rad'],
        no_robot_core_or_support_loading=peaks['robot_core_or_support_N'] <= limits['max_unintended_contact_N'],
        no_robot_attached_skin_loading=peaks['robot_attached_skin_N'] <= limits['max_unintended_contact_N'],
        no_tool_workholding_loading=peaks['tool_workholding_N'] <= limits['max_unintended_contact_N'],
        blade_contact_when_goal_passes=(peaks['blade_skin_N'] > limits['minimum_observed_blade_skin_contact_N']) if goal == 'PASS' else True,
        no_initial_fracture=report['initial_broken_joints'] == [],
        no_manual_fracture=report['manual_joint_breaks'] == 0,
        no_food_pose_writes=report['object_pose_updates_after_reset'] == 0,
        no_food_external_forces=report['food_external_forces'] == 0,
        no_tool_pose_writes=report['native_g1_control']['tool_pose_commands_after_reset'] == 0)
    if 'max_blade_core_contact_N' in limits:
        checks['no_blade_core_loading'] = peaks['blade_core_N'] <= limits['max_blade_core_contact_N']
    return dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
        task_outcome_unchanged=goal, contact_peaks=peaks, endpoint_count=len(endpoints),
        maximum_endpoint_position_error_m=position, maximum_endpoint_rotation_error_rad=rotation,
        source_persona='NOT_EVALUATED', scope='Mounted-tool mechanism diagnostics only; not complete robot/food validation')


def audit(directory, contract):
    directory = Path(directory)
    rule = read(contract)
    if rule['schema'] not in ('native_food_control_diagnostics.v1', 'native_food_control_diagnostics.v2') or rule['status'] != 'FROZEN':
        raise ValueError('Expected frozen native control diagnostic contract')
    report = read(directory/'verification.json')
    if (report.get('status') != 'EXECUTED' or report.get('error') or
            report.get('physics_validation') != 'PASS' or
            report['native_g1_control'].get('raw_physx_contact_report_error')):
        raise ValueError('Incomplete or erroneous native episode')
    if len(report['joint_names']) != 43 or len(set(report['joint_names'])) != 43:
        raise ValueError('Missing complete native G1 joint readbacks')
    fullrate = audit_episode(directory)
    contacts = []
    with gzip.open(directory/report['fullrate_observation']['path'], 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['kind'] == 'native_contact_report':
                contacts.append(row)
    # Compare independent raw-stream aggregation to the saved native report.
    found = {}
    for row in contacts:
        pair = tuple(sorted(row['colliders']))
        state = found.setdefault(pair, dict(samples=0, peak_force_N=0.))
        state['samples'] += 1
        state['peak_force_N'] = max(state['peak_force_N'], row['force_N'])
    saved = {tuple(sorted(x['colliders'])): x for x in report['native_g1_control']['raw_physx_contact_pairs']}
    if found.keys() != saved.keys() or any(found[p]['samples'] != saved[p]['samples'] or
            not math.isclose(found[p]['peak_force_N'], saved[p]['peak_force_N'], abs_tol=1e-8) for p in found):
        raise ValueError('Raw contact stream differs from reported collider pairs')
    result = score_mechanism(report, contacts, read(directory/'joint_break_events.json'), rule['limits'])
    if rule['schema'] == 'native_food_control_diagnostics.v2':
        from analyze_native_food_tracking import analyze
        tracking = analyze(directory)
        result['fullpath_tracking'] = tracking
        result['checks']['fullpath_position'] = tracking['maximum_ideal_tool_position_deviation_m'] <= rule['limits']['max_fullpath_position_error_m']
        result['checks']['fullpath_rotation'] = tracking['maximum_ideal_tool_rotation_deviation_rad'] <= rule['limits']['max_fullpath_rotation_error_rad']
        result['status'] = 'PASS' if all(result['checks'].values()) else 'FAIL'
    result.update(criterion_sha256=hashlib.sha256(Path(contract).read_bytes()).hexdigest(),
        fullrate_audit=fullrate, raw_contact_rows=len(contacts),
        evidence_sha256={name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
            for name in ('verification.json', 'joint_break_events.json', report['fullrate_observation']['path'])})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.episode, args.contract)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'task_outcome_unchanged', 'checks')}))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
