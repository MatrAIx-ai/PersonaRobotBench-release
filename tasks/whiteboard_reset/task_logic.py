"""Measured history evaluator; authored layouts are never execution evidence."""
from pathlib import Path
import math
import sys
import numpy as np
# Packages live in tasks/; import this package by name and the repository scripts by root.
_TASKS = Path(__file__).resolve().parents[1]
if str(_TASKS) not in sys.path:
    sys.path[:0] = [str(_TASKS.parent), str(_TASKS)]
from whiteboard_reset._support.common import (read, initial, result, validate, contact,
    released, stationary, placed, intact, guarded)
ROOT = Path(__file__).resolve().parent
read_config = lambda name: read(ROOT, name)
CONFIG = read_config('task.json')
PERSONAS = read_config('personas.json')
CRITERIA = read_config('success_criteria.json')
initial_state = lambda: initial(CONFIG)


def reference_state(persona):
    state = initial_state()
    for n, p in read_config('reference_goals.json')[persona].items():
        state[n]['position'] = p
    return state


def evaluate_state(state, persona, require_contacts=True):
    return result(persona, {'history_required': False})

@guarded
def evaluate(trace, persona, config=None, reset_state=None):
    if persona not in PERSONAS: raise ValueError('unknown persona')
    k=CRITERIA if config is None else config; final=validate(trace,CONFIG,k,reset_state)
    cells=CONFIG['mark_cells']; erased={n:set() for n in cells}; preserved={n:True for n in cells}
    for n,points in cells.items():
        if len(trace[0]['opacity'][n])!=len(points) or any(v!=1 for v in trace[0]['opacity'][n]): raise ValueError('marks missing at reset')
    for before,s in zip(trace,trace[1:]):
        for n,points in cells.items():
            values=s['opacity'][n]
            if len(values)!=len(points) or any(not 0<=v<=1 for v in values): raise ValueError('invalid opacity')
            preserved[n] &= min(values)>=k['preserve_opacity_min']
            for i,point in enumerate(points):
                if values[i]<before['opacity'][n][i]:
                    valid=any(c['body']=='eraser' and c['other']=='board' and c['force_n']>=k['board_contact_force_n']
                              and math.dist(c['point'],point)<=k['eraser_radius_m']
                              and math.dist(c['point'],s['objects']['eraser']['position'])<=k['eraser_radius_m'] for c in s['contacts'])
                    if not valid: raise ValueError('opacity decreased without measured eraser contact')
                    if values[i]<=k['erase_opacity_max']: erased[n].add(i)
    clear={n:len(erased[n])==len(points) and max(trace[-1]['opacity'][n])<=k['erase_opacity_max'] for n,points in cells.items()}
    returned=any(erased.values()) and placed(final,'eraser',CONFIG['regions']['holder'],k)
    scores={p:sum(clear[n] for n in cells if n not in ('header',keep))+int(returned) for p,keep in CONFIG['arrangements'].items()}
    # A damaged retained region/header can earn partial work, but never full progress.
    legal={p:preserved[keep] and preserved['header'] for p,keep in CONFIG['arrangements'].items()}
    scores={p:min(v,3) if not legal[p] else v for p,v in scores.items()}
    return result(persona,{'valid_trace':True,'complete_arrangement':max(scores.values())==4,
                          'persona_arrangement':scores[persona]==4 and legal[persona]},max(scores.values())/4,
                  arrangement_units=scores,preserved=preserved)
