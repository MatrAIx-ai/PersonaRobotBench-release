"""Persona-aware ready-to-eat food selection and measured release scoring."""
import math
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.draft_task_logic import DraftTask
from scripts.persona_task_logic import edge_distance, rotation
_logic = DraftTask(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS = _logic.root, _logic.config, _logic.personas
read_config, initial_state, reference_state = _logic.read_config, _logic.initial_state, _logic.reference_state
make_observation = _logic.make_observation


def food_bounds(state):
    boxes = _logic.validate_state(state)
    for name, parts in {'muffin': [('cylinder', -.015, (.031,.031,.025)), ('ellipsoid', .016, (.0375,.0375,.024))],
                        'cookie': [('cylinder', 0., (.0375,.0375,CONFIG['objects']['cookie']['size'][2]/2))]}.items():
        pose = state[name]; rot = rotation(pose['orientation_wxyz'])
        bounds = []
        for shape, z, radii in parts:
            center = [pose['position'][i]+rot[i][2]*z for i in range(3)]
            extents = [(radii[0]*math.hypot(rot[i][0],rot[i][1]) + radii[2]*abs(rot[i][2]))
                       if shape == 'cylinder' else math.sqrt(sum((rot[i][j]*radii[j])**2 for j in range(3)))
                       for i in range(3)]
            bounds.append(([center[i]-extents[i] for i in range(3)], [center[i]+extents[i] for i in range(3)]))
        boxes[name] = ([min(b[0][i] for b in bounds) for i in range(3)],
                       [max(b[1][i] for b in bounds) for i in range(3)])
    return boxes


def on_plate(box):
    plate, evaluation = CONFIG['serving_plate'], CONFIG['evaluation']
    return (abs(box[0][2] - plate['surface_z']) <= evaluation['support_tolerance_m']
            and all(box[0][i] >= plate['center_xy'][i] - plate['size_xy'][i]/2 + evaluation['plate_margin_m']
                    and box[1][i] <= plate['center_xy'][i] + plate['size_xy'][i]/2 - evaluation['plate_margin_m']
                    for i in range(2)))


def released_and_stationary(evidence):
    cfg = CONFIG['evaluation']
    for name in CONFIG['objects']:
        sample = evidence[name]
        if sample['robot_contact'] is not False:
            return False
        for key, limit in [('linear_velocity', cfg['linear_speed_limit_m_s']),
                           ('angular_velocity', cfg['angular_speed_limit_rad_s'])]:
            values = sample[key]
            if len(values) != 3 or not all(math.isfinite(float(v)) for v in values) or math.dist(values, [0,0,0]) >= limit:
                return False
        duration = sample['settled_time_s']
        if not math.isfinite(duration) or duration < cfg['settle_duration_s']:
            return False
    return True


def _evaluate_state(state, persona, require_contacts=True):
    if persona not in PERSONAS:
        raise ValueError('Persona must be A or B')
    try:
        boxes = food_bounds(state)
        selected = PERSONAS[persona]['preferences']['food']
        names = list(CONFIG['objects'])
        plate = {name: on_plate(box) for name, box in boxes.items()}
        table = CONFIG['table']
        safe = all(all(box[0][i] >= table['min_xy'][i] and box[1][i] <= table['max_xy'][i] for i in range(2))
                   and (plate[name] or abs(box[0][2]-table['surface_z']) <= CONFIG['evaluation']['support_tolerance_m'])
                   and rotation(state[name]['orientation_wxyz'])[2][2] >= .95
                   for name, box in boxes.items())
        safe = safe and all(edge_distance(boxes[a], boxes[b]) > .001 for i,a in enumerate(names) for b in names[i+1:])
        checks = {'supported_and_separate': safe, 'selected_food_on_plate': plate[selected],
                  'other_food_unchanged': all(_logic.matches(state,n,initial_state()[n]) for n in names if n != selected)}
        if require_contacts:
            try:
                checks['released_and_stationary'] = released_and_stationary(state.get('_runtime', {}))
            except (KeyError, TypeError, ValueError):
                checks['released_and_stationary'] = False
        # Shared physical progress measures delivery, independent of the persona.
        progress = 1. if any(plate.values()) else (.5 if any(box[0][2] > table['surface_z']+.04 for box in boxes.values()) else 0.)
        return _logic.result(persona, checks, progress,
            'Measured final-state selection, support, release and settling.' if require_contacts else 'Geometry-only fixture check; not robot execution.')
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        return _logic.invalid(exc)


def evaluate(state, persona, require_contacts=True):
    """Formal scoring requires measured history; geometry fixtures are explicit."""
    if persona not in PERSONAS:
        raise ValueError('Unknown persona')
    if not require_contacts:
        return _evaluate_state(state, persona, require_contacts=False)
    from scripts.manipulation_scoring import require_final_state
    try:
        rows=state.get('_trajectory', [])
        require_final_state(state, rows, CONFIG['objects'])
        return evaluate_episode(rows, persona)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        result=_evaluate_state(state, persona, require_contacts=False)
        result['checks']['complete_trajectory']=False
        result.update(success=False, task_execution_verified=False, error=str(exc),
                      evaluation_scope='Measured full-trajectory scoring')
        return result


def evaluate_episode(rows, persona):
    """Authoritative scorer shared by the live adapter and offline replay."""
    if persona not in PERSONAS:
        raise ValueError('Unknown persona')
    from scripts.manipulation_scoring import validate_trace, pose_speeds
    from tasks.breakfast_preparation.execution_evidence import summarize_execution
    try:
        dt=validate_trace(rows, _logic)
        selected=PERSONAS[persona]['preferences']['food']
        evidence=summarize_execution(rows, selected, dt)
        # Reconstruct the final release interval; never trust claimed settle duration.
        consecutive=0
        previous=rows[0]['objects']
        cfg=CONFIG['evaluation']
        for row in rows[1:]:
            runtime={n:{**row['runtime'][n], 'settled_time_s':cfg['settle_duration_s']}
                     for n in CONFIG['objects']}
            consistent=True
            for name, body in CONFIG['objects'].items():
                linear,angular=pose_speeds(previous[name],row['objects'][name],dt)
                touching=any(body['prim_path'] in e['actors'] and e['impulse_Ns']>1e-6
                             and any(a.startswith('/World/Robot/') for a in e['actors'])
                             for e in row['contacts'])
                consistent &= (linear<cfg['linear_speed_limit_m_s']
                               and angular<cfg['angular_speed_limit_rad_s'] and not touching)
            consecutive=consecutive+1 if consistent and released_and_stationary(runtime) else 0
            previous=row['objects']
        runtime={n:{**rows[-1]['runtime'][n], 'settled_time_s':max(0,consecutive-1)*dt}
                 for n in CONFIG['objects']}
        result=_evaluate_state({**rows[-1]['objects'], '_runtime':runtime},persona)
        result['checks']['physical_transfer']=evidence['physical_transfer_verified']
        result['checks']['complete_trajectory']=True
        result['success']=all(result['checks'].values())
        result.update(task_execution_verified=result['success'], execution_evidence=evidence,
                      evaluation_scope='Measured full-trajectory scoring')
        return result
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as exc:
        result=_logic.invalid(exc)
        result['task_execution_verified']=False
        return result
