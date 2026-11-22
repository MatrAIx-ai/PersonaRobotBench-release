"""Fail-closed beverage scoring from measured 120 Hz state/contact histories.

Reference placements remain geometric fixtures in task_logic.py. Runtime success
additionally requires an observed opposing-finger grasp, lift, transport, release,
and a settled delivery. Progress is identical when re-scoring either persona.
"""
from __future__ import annotations
import math
from beverage_selection import task_logic as geometry

DT = geometry.CONFIG['physics_dt']
MIN_GRASP_S = .05
MIN_LIFT_M = .06
SETTLE_S = .50
MAX_LINEAR_SPEED = .015
MAX_ANGULAR_SPEED = .10


def norm(values):
    return math.sqrt(sum(float(v) ** 2 for v in values))


def vector(value, size):
    return isinstance(value, (list, tuple)) and len(value) == size and all(
        isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) for x in value)


def grasp_sides(actors):
    """Opposing native thumb and index/middle contacts in the same step and hand."""
    return [side for side in ('left', 'right') if
            any(f'/{side}_hand/{side}_hand_thumb_' in a for a in actors) and
            any(f'/{side}_hand/{side}_hand_{finger}_' in a for a in actors for finger in ('index', 'middle'))]


def evaluate_trace(trace, persona):
    if persona not in geometry.PERSONAS:
        raise ValueError('Persona must be A or B')
    names = list(geometry.CONFIG['objects'])
    failure = {'success': False, 'persona': persona, 'valid_trace': False,
               'checks': {'valid_trace': False}, 'metrics': {'progress': 0.0},
               'evaluation_scope': 'Measured contact and rigid-body trajectory; no reference-state injection.'}
    try:
        if not isinstance(trace, list) or len(trace) < math.ceil(SETTLE_S / DT) + 1:
            raise ValueError('Trace is missing or too short')
        for i, row in enumerate(trace):
            if not math.isfinite(row['time_s']) or abs(row['time_s'] - i * DT) > 1e-7:
                raise ValueError('Trace must begin at zero with consecutive physics samples')
            if set(row['objects']) != set(names) or set(row['velocities']) != set(names):
                raise ValueError('Object coverage mismatch')
            for name in names:
                pose = row['objects'][name]
                if not vector(pose['position'], 3) or not vector(pose['orientation_wxyz'], 4):
                    raise ValueError('Invalid object pose')
                if abs(norm(pose['orientation_wxyz']) - 1) > .001:
                    raise ValueError('Quaternion must be normalized')
                velocities = row['velocities'][name]
                if len(velocities) != 2 or not all(vector(v, 3) for v in velocities):
                    raise ValueError('Invalid object velocity')
                actors = row['contacts'].get(geometry.CONFIG['objects'][name]['prim_path'], [])
                if not isinstance(actors, list) or any(not isinstance(p, str) or not p.startswith('/World/Robot/') for p in actors):
                    raise ValueError('Invalid contact actors')
                if i:
                    previous = trace[i-1]['objects'][name]['position']
                    displacement = norm([x-y for x,y in zip(pose['position'], previous)])
                    speed = max(norm(velocities[0]), norm(trace[i-1]['velocities'][name][0]))
                    if displacement > speed * DT + .003:
                        raise ValueError('Unexplained pose discontinuity')
        for name in names:
            initial = geometry.CONFIG['objects'][name]['initial_position']
            pose = trace[0]['objects'][name]
            if norm([x-y for x,y in zip(pose['position'], initial)]) > .002:
                raise ValueError('Episode did not begin from the common initial layout')
            if abs(pose['orientation_wxyz'][0]) < .999:
                raise ValueError('Initial bottle orientation differs from reset')
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        failure['error'] = str(exc)
        return failure
    history = {}
    final_rows = trace[-(math.ceil(SETTLE_S / DT)+1):]
    final_geometry = geometry.evaluate(trace[-1]['objects'], persona)
    for name in names:
        path = geometry.CONFIG['objects'][name]['prim_path']
        contacted = False
        grasp_run = 0
        grasp_step = lift_step = transport_step = None
        drop = False
        airborne_gap = longest_airborne_gap = 0
        for i, row in enumerate(trace):
            actors = row['contacts'].get(path, [])
            contacted |= bool(actors)
            grasp_run = grasp_run + 1 if grasp_sides(actors) else 0
            if grasp_step is None and grasp_run * DT >= MIN_GRASP_S:
                grasp_step = i
            p = row['objects'][name]['position']
            if grasp_step is not None and i > grasp_step and p[2] >= geometry.CONFIG['objects'][name]['initial_position'][2] + MIN_LIFT_M:
                # Lift must happen while opposing contacts are still measured.
                if grasp_sides(actors) and lift_step is None:
                    lift_step = i
            if lift_step is not None and i > lift_step:
                initial = geometry.CONFIG['objects'][name]['initial_position']
                if norm([p[j]-initial[j] for j in (0,1)]) >= .12 and actors and transport_step is None:
                    transport_step = i
            if lift_step is not None and i > lift_step:
                box = geometry.bounds(name, row['objects'][name])
                on_support = any(geometry.supported(box, region) for region in geometry.CONFIG['regions'].values())
                airborne_gap = airborne_gap + 1 if not on_support and not grasp_sides(actors) else 0
                longest_airborne_gap = max(longest_airborne_gap, airborne_gap)
            # The lowest legitimate support is the receiver at 0.82 m.
            if p[2] < .89:
                drop = True
        supported_released = all(
            geometry.supported(geometry.bounds(name, r['objects'][name]), geometry.CONFIG['regions']['receiver'])
            and geometry.rotation(r['objects'][name]['orientation_wxyz'])[2][2] >= .97
            and not r['contacts'].get(path)
            and norm(r['velocities'][name][0]) < MAX_LINEAR_SPEED
            and norm(r['velocities'][name][1]) < MAX_ANGULAR_SPEED
            for r in final_rows)
        other_bottles_safe = all(
            geometry.supported(geometry.bounds(other, r['objects'][other]), geometry.CONFIG['regions']['fridge'])
            and geometry.rotation(r['objects'][other]['orientation_wxyz'])[2][2] >= .97
            and not r['contacts'].get(geometry.CONFIG['objects'][other]['prim_path'])
            for r in trace for other in names if other != name)
        complete = (transport_step is not None and trace[transport_step]['time_s'] < final_rows[0]['time_s']
                    and supported_released and other_bottles_safe and not drop and longest_airborne_gap * DT <= .10)
        milestones = [contacted, grasp_step is not None, lift_step is not None,
                      transport_step is not None, complete]
        history[name] = {'contacted': contacted, 'grasp_step': grasp_step,
                         'lift_step': lift_step, 'transport_step': transport_step,
                         'released_and_settled': supported_released, 'dropped': drop,
                         'max_airborne_grasp_gap_s': longest_airborne_gap * DT,
                         'other_bottles_undisturbed': other_bottles_safe,
                         'physical_delivery': complete,
                         'progress': sum(milestones) / len(milestones)}
    delivered = [n for n,v in history.items() if v['physical_delivery']]
    selected = geometry.PERSONAS[persona]['preferences']['beverage']
    checks = {'valid_trace': True, 'no_unexpected_robot_contacts': not any(r.get('unexpected_contacts', []) for r in trace),
              'one_physical_delivery': len(delivered) == 1,
              'preferred_drink_delivered': delivered == [selected],
              'valid_final_geometry': bool(final_geometry['success'])}
    return {'success': all(checks.values()), 'persona': persona, 'valid_trace': True,
            'checks': checks, 'metrics': {'progress': max(v['progress'] for v in history.values()),
                                        'physical_deliveries': delivered, 'bottles': history},
            'evaluation_scope': failure['evaluation_scope']}
