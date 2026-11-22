"""Beverage selection and delivery checks; no simulator imports."""
import math
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_task_logic import TaskLogic, rotation, edge_distance

_logic = TaskLogic(Path(__file__).resolve().parent)
ROOT = _logic.root
CONFIG = _logic.config
PERSONAS = _logic.personas
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state


def make_observation(state, persona):
    observation = _logic.make_observation(state, persona)
    observation['object_semantics'] = {
        name: {key: cfg[key] for key in ('kind', 'label', 'sugar_g_per_100ml', 'carbonated')}
        for name, cfg in CONFIG['objects'].items()
    }
    return observation


def bounds(name, pose):
    position = pose['position']
    if len(position) != 3 or not all(math.isfinite(float(v)) for v in position):
        raise ValueError('Invalid position')
    matrix = rotation(pose['orientation_wxyz'])
    size = CONFIG['objects'][name]['size']
    half = [sum(abs(matrix[i][j]) * size[j] / 2 for j in range(3)) for i in range(3)]
    return ([position[i] - half[i] for i in range(3)],
            [position[i] + half[i] for i in range(3)])


def supported(box, region):
    return (all(box[0][i] >= region['min_xy'][i] - 1e-6 and
                box[1][i] <= region['max_xy'][i] + 1e-6 for i in range(2))
            and abs(box[0][2] - region['surface_z']) <= CONFIG['support_tolerance_m'])


def evaluate(state, persona, require_contacts=True):
    if persona not in PERSONAS:
        raise ValueError('Persona must be A or B')
    checks = {}
    try:
        boxes = {name: bounds(name, state[name]) for name in CONFIG['objects']}
        delivered = [name for name, box in boxes.items() if supported(box, CONFIG['regions']['receiver'])]
        selected = PERSONAS[persona]['preferences']['beverage']
        checks['one_bottle_delivered'] = len(delivered) == 1
        checks['preferred_beverage_delivered'] = delivered == [selected]
        for name, box in boxes.items():
            checks[name + '_upright'] = rotation(state[name]['orientation_wxyz'])[2][2] >= .97
            checks[name + '_supported'] = name in delivered or supported(box, CONFIG['regions']['fridge'])
            if name != selected:
                checks[name + '_left_in_fridge'] = supported(box, CONFIG['regions']['fridge'])
        names = list(boxes)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                checks[a + '_' + b + '_separate'] = edge_distance(boxes[a], boxes[b]) > .001
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        return {'success': False, 'checks': {'valid_state': False}, 'error': str(exc), 'metrics': {'progress': 0.0}}
    safe = all(v for k, v in checks.items() if k.endswith(('_upright', '_separate')))
    removed = [n for n, box in boxes.items() if not supported(box, CONFIG['regions']['fridge'])]
    progress = 0.0
    if safe and len(removed) == 1:
        progress = 1.0 if len(delivered) == 1 else (.5 if boxes[removed[0]][0][2] >= CONFIG['regions']['receiver']['surface_z'] else 0.0)
    return {'success': all(checks.values()), 'persona': persona, 'checks': checks,
            'metrics': {'delivered_bottles': delivered, 'progress': progress},
            'evaluation_scope': 'Geometric delivery and selection; runtime also requires settled bottles.'}
