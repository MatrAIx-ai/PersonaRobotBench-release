"""Separate MEB ABLA second-form development task on current native landmarks.

No legacy calibration, source trajectory, broad TID recognition or persona
claim. The documented chin-to-cheek alternative remains valid outside scope.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from sign_tree211 import geometry as rigid_hand_geometry, unit
from components_sign_humanoid_metrics import measurements as native_measurements, _two_hand_trace

FAMILY = 'sister201_paired_fingers_chin_then_rise'
VERSION = 'AUTSL-SISTER201-MEB-SECOND-MANUAL-DEVELOPMENT-1'
SOURCE = dict(dataset='autsl', sample_id='signer0_sample431', user_id='signer0', semantic_action='sister', variation_id=None)
VIDEO_SHA256 = '6e9933952c4ea9145ebbd78fbfbd4405e54b2b9a8a4ddfa9b96edecff90e9008'


def validate_contract(contract):
    if (contract.get('version') != VERSION or contract.get('family') != FAMILY
            or contract.get('source_condition') != SOURCE or contract.get('hands') != 'two'
            or contract.get('evaluation_scope', {}).get('status') != 'DEVELOPMENT_ONLY'
            or contract.get('source_video', {}).get('sha256') != VIDEO_SHA256
            or contract.get('source_persona_applicability', {}).get('status') != 'N/A'):
        raise ValueError('Wrong exact source or scoped SISTER201 development contract')
    if not finite(contract['criteria']):
        raise ValueError('Nonfinite SISTER201 criterion')


def geometry(frame, spec):
    value = rigid_hand_geometry(frame, spec)  # validated finite rigid basis on both real hands
    links, bodies = spec['links'], frame['bodies']
    position = lambda name: np.asarray(bodies[links[name]]['position'], float)
    origin = (position('left_shoulder_pitch_link') + position('right_shoulder_pitch_link')) / 2
    q = np.asarray(bodies[links['torso_link']]['quaternion_wxyz'])
    torso = Rotation.from_quat(q[[1, 2, 3, 0]])
    tips, axes = {}, {}
    chin = spec['contact_sites']['chin']
    anchor, normal = np.asarray(chin['point_body_m']), unit(chin['normal_body'])
    offsets = {}
    for digit in ('index', 'middle'):
        tip = torso.inv().apply(position('right_' + digit + '_fingertip') - origin)
        axis = torso.inv().apply(unit(position('right_' + digit + '_fingertip') - position('right_' + digit + '_PP')))
        delta = tip - anchor
        tips[digit], axes[digit] = tip.tolist(), axis.tolist()
        offsets[digit] = dict(normal_m=float(delta @ normal), lateral_m=float(np.linalg.norm(delta - (delta @ normal) * normal)))
    value.update(paired_tips_body_m=tips, paired_axes_body=axes, chin_offsets_m=offsets,
                 paired_axis_dot=float(np.dot(axes['index'], axes['middle'])),
                 paired_joint_separation_max_m=max(float(np.linalg.norm(position('right_index_' + part)
                                                                        - position('right_middle_' + part)))
                                                   for part in ('PP', 'MP', 'DP', 'fingertip')),
                 pair_center_body_m=np.mean(list(tips.values()), axis=0).tolist())
    return value


def measurements(frame, spec):
    value = geometry(frame, spec)
    row = native_measurements(frame, spec)
    row['sister201'] = value
    return row


def pose_terms(value, c):
    hand = value['hands']['right']
    return dict(
        paired_fingers_open=all(hand['digits'][d]['curvature_deg'] <= c['open_curvature_max_deg']
                               and hand['digits'][d]['reach_ratio'] >= c['open_reach_min'] for d in ('index', 'middle')),
        paired_fingers_adjacent=(value['paired_axis_dot'] >= c['pair_axis_dot_min']
                                 and value['paired_joint_separation_max_m'] <= c['paired_joint_separation_max_m']),
        other_fingers_closed=all(hand['digits'][d]['curvature_deg'] >= c['closed_curvature_min_deg']
                                 and hand['digits'][d]['reach_ratio'] <= c['closed_reach_max'] for d in ('ring', 'pinky')),
        thumb_folded=hand['digits']['thumb']['curvature_deg'] >= c['thumb_curvature_min_deg']
                     and hand['digits']['thumb']['reach_ratio'] <= c['thumb_reach_max'],
        fingers_up=min(axis[2] for axis in value['paired_axes_body'].values()) >= c['fingers_up_min'])


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list, np.ndarray)):
        return all(finite(v) for v in value)
    return bool(np.isfinite(value)) if isinstance(value, (int, float, np.number)) else True


def require_numeric(value, shape=None):
    array = np.asarray(value)
    if array.dtype.kind not in 'ifu' or not np.isfinite(array).all() or (shape is not None and array.shape != shape):
        raise ValueError('Malformed or nonfinite numeric measurement')
    return array


def score(rows, criteria, joint_limits):
    c = criteria
    invalid = dict(outcome='NOT_EVALUABLE', physical_checks_pass=False)
    if len(rows) < 2 or not finite(rows) or not finite(joint_limits) or not finite(c):
        return dict(invalid, reason='Missing or nonfinite measured fields')
    try:
        for row in rows:
            for field in ('t', 'base_anchor_error_m', 'hand_hull_distance_min_m', 'hands_gap_m', 'hands_separation_m'):
                require_numeric(row[field], ())
            require_numeric(row['joint_positions_rad'], (len(joint_limits),))
            for hand in (row, row['left']):
                require_numeric(hand['palm_center_body_m'], (3,))
                require_numeric(hand['hand_hull_distance_min_m'], ())
                q = require_numeric(hand['hand_quaternion_xyzw'], (4,))
                if np.linalg.norm(q) < 1e-7:
                    raise ValueError('Degenerate measured orientation')
            value = row['sister201']
            vectors = [value['pair_center_body_m'], value['hands']['left']['palm_body_m'],
                       value['hands']['right']['palm_normal_body'], *[value['paired_axes_body'][d] for d in ('index', 'middle')]]
            for vector in vectors:
                require_numeric(vector, (3,))
            require_numeric(value['paired_axis_dot'], ()); require_numeric(value['paired_joint_separation_max_m'], ())
            for digit in ('index', 'middle', 'ring', 'pinky', 'thumb'):
                shape = value['hands']['right']['digits'][digit]
                require_numeric(shape['curvature_deg'], ()); require_numeric(shape['reach_ratio'], ())
            for digit in ('index', 'middle'):
                offset = value['chin_offsets_m'][digit]
                require_numeric(offset['normal_m'], ()); require_numeric(offset['lateral_m'], ())
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        return dict(invalid, reason='Malformed required measured geometry: ' + str(exc))
    times, physical = _two_hand_trace(rows, c, joint_limits)
    if physical.get('outcome') == 'NOT_EVALUABLE':
        return {**physical, 'physical_checks_pass': False}
    separation = min(row['hands_separation_m'] for row in rows)
    physical['physical']['hand_forearm_nonpenetration'] = separation >= -c['hands_penetration_max_m']
    values = [r['sister201'] for r in rows]
    pose = np.asarray([all(pose_terms(v, c).values()) for v in values])
    centers = np.asarray([v['pair_center_body_m'] for v in values])
    contact = np.asarray([good and v['hands']['right']['palm_normal_body'][0] <= -c['contact_palm_toward_min']
                          and all(c['contact_normal_band_m'][0] <= o['normal_m'] <= c['contact_normal_band_m'][1]
                                  and o['lateral_m'] <= c['contact_lateral_max_m'] for o in v['chin_offsets_m'].values())
                          for good, v in zip(pose, values)])
    first = max(0, int(np.searchsorted(times, times[-1] - c['final_hold_s'], side='right') - 1))
    final_shape = bool(pose[first:].all())
    contacts, start = [], None
    for index, good in enumerate([*contact, False]):
        if good and start is None:
            start = index
        if not good and start is not None:
            end = index - 1
            if times[end] - times[start] >= c['contact_min_s'] - 1e-8:
                contacts.append((start, end))
            start = None
    sequences = []
    for start, end in contacts:
        rise = centers[first:, 2] - centers[end, 2]
        drift = np.linalg.norm(centers[end:, :2] - centers[end, :2], axis=1)
        final_time = times[first] - times[end]
        passed = (end < first and 0 < final_time <= c['rise_max_s'] and pose[end:].all()
                  and np.all(rise >= c['rise_min_m']) and np.all(rise <= c['rise_max_m'])
                  and float(drift.max()) <= c['horizontal_drift_max_m'])
        sequences.append(dict(contact_start_s=float(times[start]), contact_end_s=float(times[end]),
                              final_rise_range_m=[float(rise.min()), float(rise.max())],
                              horizontal_drift_max_m=float(drift.max()), met=bool(passed)))
    left = np.asarray([v['hands']['left']['palm_body_m'] for v in values])
    inactive = float(np.linalg.norm(left - left[0], axis=1).max()) <= c['inactive_hand_max_m']
    physical_pass = bool(all(physical['physical'].values()))
    checks = dict(paired_chin_contact_then_rise=any(s['met'] for s in sequences), final_paired_finger_pose=final_shape,
                  final_stable_hold=bool(physical['final_ok']), inactive_other_hand=inactive)
    return dict(version=VERSION, outcome='PASS' if all(checks.values()) and physical_pass else 'FAIL',
                checks=checks, physical_checks_pass=physical_pass, physical=physical, sequences=sequences,
                frames_with_pose=int(pose.sum()), frames_with_chin_contact=int(contact.sum()),
                source_persona='N/A', broad_TID_SISTER_validity='NOT_EVALUATED_ALTERNATIVE_VALID_FORMS_NOT_REJECTED',
                scope='MEB second ABLA manual-form development task on explicit native chin/fingertip proxies; no full recognition or source trajectory claim.')
