"""Lossless observational evidence for the existing food precontact hold rule.

This observer does not select actions, alter physics, or award task success.
The separate reader recomputes hold from joint readbacks, contacts and fracture
events, without reading the simulator's accumulated hold value as input.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = 'food.fullrate_observation/1'
NATIVE_SCHEMA = 'food.fullrate_observation/2'


def native_header(clip, names):
    """Bind the actual articulation readback order before any native step."""
    if (not isinstance(names, list) or len(names) != 43
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError('Native G1 observer requires 43 unique measured joint names')
    return dict(kind='header', schema=NATIVE_SCHEMA, clip_id=clip, dt_s=1 / 480,
                joint_names=names, joint_units=['rad'] * len(names), joint_dtype='float32',
                tool_pose='world_position_m_and_quaternion_wxyz')


def tool_motion_rates(previous_position, previous_quaternion, position, quaternion, dt):
    """Measured world translation and full rotation, preserving the hold limits.

    The fixture's max-axis translational rule remains unchanged. Quaternion
    distance generalizes its sole wrist angle to all native tool rotations;
    q and -q encode the same pose and must not introduce a false angular jump.
    """
    p0, p1 = np.asarray(previous_position, float), np.asarray(position, float)
    q0, q1 = np.asarray(previous_quaternion, float), np.asarray(quaternion, float)
    if (p0.shape != (3,) or p1.shape != (3,) or q0.shape != (4,) or q1.shape != (4,)
            or not np.isfinite(np.r_[p0, p1, q0, q1, dt]).all() or dt <= 0
            or not np.isclose(np.linalg.norm(q0), 1., atol=1e-4, rtol=0)
            or not np.isclose(np.linalg.norm(q1), 1., atol=1e-4, rtol=0)):
        raise ValueError('Native tool observer requires finite world positions and unit quaternions')
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    # This equivalent form is stable for the tiny per-step rotations measured
    # at 480 Hz, where acos(dot(q0,q1)) loses precision near one.
    angle = 4. * math.atan2(float(np.linalg.norm(q1 - q0)), float(np.linalg.norm(q1 + q0)))
    return float(np.max(np.abs(p1 - p0)) / dt), angle / dt


class FullRateTrace:
    def __init__(self, path, clip, *, native_g1=False):
        self.path = Path(path)
        self.raw = self.path.open('xb')
        self.stream = gzip.GzipFile(filename='', mode='wb', fileobj=self.raw, mtime=0)
        self.rows = self.steps = 0
        self.closed = False
        self.clip, self.native_g1 = clip, native_g1
        self.schema = NATIVE_SCHEMA if native_g1 else SCHEMA
        self.native_bound = False
        if not native_g1:
            self.write(dict(kind='header', schema=SCHEMA, clip_id=clip,
                            dt_s=1 / 480, joint_units=['m', 'm', 'm', 'rad']))

    def bind_native_joints(self, names):
        if not self.native_g1 or self.native_bound or self.rows:
            raise ValueError('Native joint binding must occur exactly once before observations')
        header = native_header(self.clip, list(names))
        self.native_bound = True
        self.write(header)

    def write(self, row):
        if self.native_g1 and not self.native_bound:
            raise ValueError('Bind native joint readback order before writing observations')
        self.stream.write((json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode())
        self.rows += 1
        self.steps += row['kind'] == 'step'

    def close(self, complete):
        if not self.closed:
            self.stream.close()
            self.raw.close()
            self.closed = True
        return dict(schema=self.schema, path=self.path.name, rows=self.rows,
                    steps=self.steps, complete=bool(complete and (not self.native_g1 or self.native_bound)),
                    bytes=self.path.stat().st_size,
                    sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    scope=('Native G1 joints and measured world tool pose; hold/contact observer only, task and source-persona results separate'
                           if self.native_g1 else 'Full-rate hold/contact observer; task and source-persona results separate'))


def audit_hold(path, manifest):
    path = Path(path)
    schema = manifest.get('schema')
    if schema not in (SCHEMA, NATIVE_SCHEMA) or manifest.get('complete') is not True:
        raise ValueError('Missing or incomplete full-rate observation')
    if path.stat().st_size != manifest['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Full-rate observation hash/size mismatch')
    rows = steps = raw_contact_report_rows = 0
    time = hold = longest = 0.
    previous = None
    previous_tool = None
    first_contact = None
    breaks = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        header = json.loads(next(stream))
        expected_header = (native_header(header.get('clip_id'), header.get('joint_names'))
                           if schema == NATIVE_SCHEMA else
                           dict(kind='header', schema=SCHEMA, clip_id=header.get('clip_id'),
                                dt_s=1 / 480, joint_units=['m', 'm', 'm', 'rad']))
        if header != expected_header:
            raise ValueError('Unexpected observer header')
        dt = header['dt_s']
        rows += 1
        for line in stream:
            row = json.loads(line)
            rows += 1
            kind = row['kind']
            if kind == 'native_contact_report':
                stamp, force = row.get('t'), row.get('force_N')
                colliders, points = row.get('colliders'), row.get('contact_points')
                if (schema != NATIVE_SCHEMA or type(stamp) not in (int, float)
                        or not math.isfinite(stamp) or stamp < 0
                        or min(abs(stamp - time), abs(stamp - (time - dt))) > 1e-9
                        or type(force) not in (int, float) or not math.isfinite(force) or force < 0
                        or not isinstance(colliders, list) or len(colliders) != 2
                        or any(not isinstance(value, str) or not value for value in colliders)
                        or type(points) is not int or points <= 0
                        or not isinstance(row.get('phase'), str) or not row['phase']):
                    raise ValueError('Invalid native raw-contact diagnostic')
                # Raw collider-pair callbacks diagnose filtering/embodiment.
                # They do not redefine the original filtered first-contact or
                # hold check and are not an additional physics step.
                raw_contact_report_rows += 1
                continue
            if kind == 'joint_break':
                event = row['event']
                if not math.isfinite(event['t']) or abs(event['t'] - time) > 1e-9:
                    raise ValueError('Fracture callback clock mismatch')
                breaks.append(event)
                if first_contact is None:
                    first_contact = event['t']
                continue
            if kind == 'sample_contact':
                force = row['contact_peak_N']
                if not math.isfinite(force) or force < 0 or not math.isfinite(row['t']) or abs(row['t'] - time) > 1e-9:
                    raise ValueError('Invalid sampled contact')
                if force > .01 and row['phase'] != 'initial_settle' and first_contact is None:
                    first_contact = time
                continue
            if (kind != 'step' or type(row['step']) is not int or row['step'] != steps + 1
                    or not math.isfinite(row['t']) or abs(row['t'] - (time + dt)) > 1e-9):
                raise ValueError('Missing, duplicate or invalid physics step')
            if row['joint_dtype'] not in (('float32',) if schema == NATIVE_SCHEMA else ('float32', 'float64')):
                raise ValueError('Unsupported joint readback dtype')
            q = np.asarray(row['joints'], dtype=row['joint_dtype'])
            force = row['contact_peak_N']
            if q.shape != ((43,) if schema == NATIVE_SCHEMA else (4,)) or not np.isfinite(q).all() or not math.isfinite(force) or force < 0:
                raise ValueError('Invalid measured joint/contact values')
            time = row['t']
            steps += 1
            if force > .01 and row['phase'] != 'initial_settle' and first_contact is None:
                first_contact = time
            if schema == NATIVE_SCHEMA:
                position, quaternion = row.get('tool_position_m'), row.get('tool_quaternion_wxyz')
                # Validate even the first step, when no velocity can be computed.
                tool_motion_rates(position, quaternion, position, quaternion, dt)
                rates = (tool_motion_rates(*previous_tool, position, quaternion, dt)
                         if previous_tool is not None else None)
                stable = rates is not None and rates[0] < .001 and rates[1] < .01
                previous_tool = (position, quaternion)
            else:
                stable = (previous is not None and
                          np.max(np.abs(q[:3] - previous[:3])) / dt < .001 and
                          abs(q[3] - previous[3]) / dt < .01)
            if row['phase'] == 'hold' and first_contact is None and stable:
                hold += dt
                longest = max(longest, hold)
            else:
                hold = 0.
            previous = q
    if rows != manifest['rows'] or steps != manifest['steps'] or steps == 0:
        raise ValueError('Full-rate observation coverage mismatch')
    result = dict(clip_id=header['clip_id'], rows=rows, steps=steps, final_sim_seconds=time,
                recomputed_hold_s=longest, first_contact_time_s=first_contact,
                break_events=breaks, source_persona='N/A / NOT VALIDATED')
    if schema == NATIVE_SCHEMA:
        result.update(observation_schema=NATIVE_SCHEMA, native_joint_names=header['joint_names'],
                      native_joint_units=header['joint_units'],
                      raw_contact_report_rows=raw_contact_report_rows,
                      hold_measurement='Measured world tool pose; max-axis translation and full quaternion rotation')
    return result


def audit_episode(directory):
    directory = Path(directory)
    report = json.loads((directory / 'verification.json').read_text())
    if report.get('status') != 'EXECUTED' or report.get('error') or report.get('terminal_scoring_error'):
        raise ValueError('Episode execution is incomplete')
    metadata = report['fullrate_observation']
    if Path(metadata['path']).name != metadata['path']:
        raise ValueError('Observation must be a task-local basename')
    result = audit_hold(directory / metadata['path'], metadata)
    if result['clip_id'] != report['parameters']['clip'] or result['steps'] != report['physics_steps']:
        raise ValueError('Episode identity/step count mismatch')
    for observed, expected in [(result['recomputed_hold_s'], report['persona_checker']['hold_s']),
                               (result['final_sim_seconds'], report['final_sim_seconds'])]:
        if not math.isfinite(expected) or abs(observed - expected) > 1e-9:
            raise ValueError('Recomputed observation differs from report')
    if result['first_contact_time_s'] != report['first_tool_contact_time_s']:
        raise ValueError('First contact differs from report')
    if result['break_events'] != json.loads((directory / 'joint_break_events.json').read_text()):
        raise ValueError('Fracture events differ from full-rate stream')
    result.update(status='PASS_INDEPENDENT_FULLRATE_HOLD_RECOMPUTATION',
                  report_sha256=hashlib.sha256((directory / 'verification.json').read_bytes()).hexdigest(),
                  observation_sha256=metadata['sha256'],
                  task_success_implied=False, human_review='PENDING')
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = audit_episode(a.run)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != 'break_events'}))
