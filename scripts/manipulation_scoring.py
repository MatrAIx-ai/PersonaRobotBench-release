"""Shared trace validation for the breakfast and camera task scorers (no simulator)."""
import math


def validate_trace(rows, logic):
    if not isinstance(rows,list) or len(rows)<2:
        raise ValueError('A complete measured trajectory is required')
    dt=logic.config['physics_dt']
    for i,row in enumerate(rows):
        if type(row['step']) is not int or row['step']!=i:
            raise ValueError('Consecutive physics steps starting at zero required')
        if not math.isfinite(row['time_s']) or abs(row['time_s']-i*dt)>1e-8:
            raise ValueError('Trace timestamps must match the configured physics clock')
        logic.validate_state(row['objects'])
        for event in row['contacts']:
            if len(event['actors'])!=2 or not all(isinstance(p,str) for p in event['actors']):
                raise ValueError('Invalid contact actors')
            if not math.isfinite(event['impulse_Ns']) or event['impulse_Ns']<0:
                raise ValueError('Invalid contact impulse')
    if not all(logic.matches(rows[0]['objects'],n,p) for n,p in logic.initial_state().items()):
        raise ValueError('Trace does not start at the shared initial scene')
    return dt


def require_final_state(state, rows, names):
    if not rows or any(state[n]!=rows[-1]['objects'][n] for n in names):
        raise ValueError('Reported final state differs from the measured trajectory')


def pose_speeds(previous, current, dt):
    """Translation and shortest quaternion rotation speeds from measured poses."""
    linear = math.dist(previous['position'], current['position']) / dt
    a, b = previous['orientation_wxyz'], current['orientation_wxyz']
    scale = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
    cosine = min(1., abs(sum(x*y for x,y in zip(a,b))) / scale)
    angular = 2 * math.acos(cosine) / dt
    return linear, angular
