"""Offline measurement helpers for the whiteboard reset package.

Trace samples are evaluator inputs from a trusted recorder, never policy observations.
No success, damage, fastening, routing or erased-region flags are consumed.
"""
import copy
import json
import math
from pathlib import Path
import numpy as np


def read(root, name):
    return json.loads((Path(root) / 'config' / name).read_text())


def result(persona, checks, progress=0., **metrics):
    checks = {k: bool(v) for k, v in checks.items()}
    return {'persona': persona, 'success': all(checks.values()), 'checks': checks,
            'metrics': {'progress': float(progress), **metrics}}


def pose(position):
    return {'position': list(position), 'orientation_wxyz': [1., 0., 0., 0.]}


def initial(config):
    return {n: pose(c['initial_position']) for n, c in config['objects'].items()}


def validate(trace, config, criteria, reset_state=None):
    if not isinstance(trace, list) or len(trace) < 2:
        raise ValueError('complete sampled history required')
    # JSON roundtrip rejects NaN/Infinity anywhere, including otherwise unused fields.
    json.dumps(trace, allow_nan=False)
    times = [s['time_s'] for s in trace]
    if abs(times[0]) > 1e-9 or times[-1] < criteria['settle_s']:
        raise ValueError('history must begin at reset and include release dwell')
    if any(not 0 < b-a <= criteria['max_sample_gap_s'] + 1e-9 for a,b in zip(times,times[1:])):
        raise ValueError('nonmonotonic or sparse history')
    for s in trace:
        for n, c in config['objects'].items():
            o = s['objects'][n]
            if len(o['position']) != 3 or len(o['orientation_wxyz']) != 4:
                raise ValueError('invalid pose')
            if abs(np.linalg.norm(o['orientation_wxyz'])-1) > .001:
                raise ValueError('invalid orientation')
        for c in s['contacts']:
            if (len(c['point']) != 3 or len(c['normal']) != 3 or c['force_n'] < 0
                    or not isinstance(c['body'],str) or not isinstance(c['other'],str)):
                raise ValueError('invalid contact')
    for n, o in (initial(config) if reset_state is None else reset_state).items():
        if (math.dist(trace[0]['objects'][n]['position'], o['position']) > criteria['reset_tolerance_m']
                or abs(np.dot(trace[0]['objects'][n]['orientation_wxyz'],o['orientation_wxyz'])) < .999):
            raise ValueError('not the common reset')
    return [s for s in trace if s['time_s'] >= times[-1]-criteria['settle_s']-1e-9]


def contact(s, body, other=None, threshold=.01):
    return any(c['body'] == body and (other is None or c['other'] == other)
               and c['force_n'] >= threshold and c['normal'][2] >= .8 for c in s['contacts'])


def released(s, names):
    return not any(c['body'] in names and c['other'].startswith('robot') and c['force_n'] > .01
                   for c in s['contacts'])


def stationary(samples, names, speed):
    return all(math.dist(a['objects'][n]['position'], b['objects'][n]['position']) /
               (b['time_s']-a['time_s']) <= speed
               and abs(np.dot(a['objects'][n]['orientation_wxyz'],b['objects'][n]['orientation_wxyz'])) >= .999
               for a,b in zip(samples,samples[1:]) for n in names)


def placed(samples, name, region, criteria):
    return all(math.dist(s['objects'][name]['position'], region['center']) <= region['tolerance_m']
               and abs(s['objects'][name]['orientation_wxyz'][0]) >= math.cos(math.radians(criteria['alignment_deg'])/2)
               and contact(s, name, region['support']) and released(s,[name]) for s in samples) and stationary(samples,[name],criteria['settled_speed_m_s'])


def intact(trace, names, config, criteria):
    return all(math.dist(s['objects'][n]['dimensions_m'],config['objects'][n]['size']) <= criteria['deformation_m']
               and max((c['force_n'] for c in s['contacts'] if c['body']==n),default=0) <= criteria['damage_force_n']
               for s in trace for n in names)


def guarded(evaluator):
    def wrapped(trace, persona, config=None, **kwargs):
        try:
            return evaluator(trace, persona, config, **kwargs)
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError) as exc:
            return {**result(persona, {'valid_trace':False}), 'error':str(exc)}
    return wrapped
