"""Source-derived TREE 211 manual-form development measurements.

This is a new scoped manual task, not the legacy bilateral MEB TREE criterion,
general TID recognition, source trajectory replay or a persona criterion.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from components_sign_humanoid_kinematics import hand_frame
from components_sign_humanoid_metrics import _two_hand_trace, measurements as native_measurements

FAMILY = 'tree211_upright_over_cross_forearm'
VERSION = 'AUTSL-TREE211-SOURCE-MANUAL-DEVELOPMENT-1'
SOURCE = {'dataset': 'autsl', 'sample_id': 'signer0_sample16', 'user_id': 'signer0',
          'semantic_action': 'tree', 'variation_id': None}
VIDEO_SHA256 = '5d2c970ebb22dd6df274bd518c1bd14909ada9f7332681f05436c2065f605bef'


def unit(value):
    value = np.asarray(value, float)
    length = np.linalg.norm(value)
    if value.shape != (3,) or not np.isfinite(value).all() or length < 1e-7:
        raise ValueError('Nonfinite or degenerate measured geometry')
    return value / length


def validate_contract(contract):
    if (contract.get('version') != VERSION or contract.get('family') != FAMILY
            or contract.get('source_condition') != SOURCE or contract.get('hands') != 'two'
            or contract.get('evaluation_scope', {}).get('status') != 'DEVELOPMENT_ONLY'
            or contract.get('source_video', {}).get('sha256') != VIDEO_SHA256):
        raise ValueError('Wrong exact source or development contract')
    if contract.get('source_persona_applicability', {}).get('status') != 'N/A':
        raise ValueError('TREE211 has no admitted source persona criterion')
    criteria = contract['criteria']
    if not all(np.isfinite(value) for key, value in criteria.items() if isinstance(value, (float, int))):
        raise ValueError('Nonfinite criterion')


def geometry(frame, spec):
    """Measure both real hands; left chirality is explicit, with no reflected pose data."""
    links, bodies = spec['links'], frame['bodies']
    positions = {name: np.asarray(bodies[path]['position'], float) for name, path in links.items()}
    if not np.isfinite(float(frame['t'])) or any(value.shape != (3,) or not np.isfinite(value).all()
                                              for value in positions.values()):
        raise ValueError('Invalid measured time or positions')
    quaternion = np.asarray(bodies[links['torso_link']]['quaternion_wxyz'], float)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-7:
        raise ValueError('Invalid measured torso quaternion')
    torso = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
    shoulder_mid = (positions['left_shoulder_pitch_link'] + positions['right_shoulder_pitch_link']) / 2
    width = float(np.linalg.norm(positions['left_shoulder_pitch_link'] - positions['right_shoulder_pitch_link']))
    if width < 1e-7:
        raise ValueError('Degenerate shoulder width')
    local = lambda point: torso.inv().apply(point - shoulder_mid)
    hands = {}
    for side in ('left', 'right'):
        renamed = {'right_' + name[len(side) + 1:]: value for name, value in positions.items() if name.startswith(side + '_')}
        root = renamed['right_hand_C_MC']
        knuckles = np.mean([renamed[f'right_{digit}_MCP_VL'] for digit in ('index', 'middle', 'ring')], axis=0)
        longitudinal = unit(knuckles - root)
        across = renamed['right_index_MCP_VL'] - renamed['right_ring_MCP_VL']
        unit(across - longitudinal * (across @ longitudinal))
        hand = hand_frame(renamed)
        palmar = hand['palmar'] * (-1 if side == 'left' else 1)
        digits = {}
        for digit in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            parts = ('MC', 'PP', 'DP', 'fingertip') if digit == 'thumb' else ('PP', 'MP', 'DP', 'fingertip')
            chain = np.asarray([positions[f'{side}_{digit}_{part}'] for part in parts])
            segments = np.diff(chain, axis=0)
            lengths = np.linalg.norm(segments, axis=1)
            if np.min(lengths) < 1e-7:
                raise ValueError('Degenerate measured digit chain')
            directions = segments / lengths[:, None]
            bend = np.arccos(np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1., 1.))
            digits[digit] = {'curvature_deg': float(np.degrees(bend).sum()),
                             'reach_ratio': float(np.linalg.norm(chain[-1] - chain[0]) / lengths.sum())}
        bearing = [float(np.arctan2(unit(positions[f'{side}_{d}_fingertip'] - positions[f'{side}_{d}_PP']) @ hand['thumb_side'],
                                   unit(positions[f'{side}_{d}_fingertip'] - positions[f'{side}_{d}_PP']) @ hand['metacarpal']))
                   for d in ('index', 'middle', 'ring', 'pinky')]
        hands[side] = dict(palm_body_m=local(hand['center']).tolist(), palm_normal_body=torso.inv().apply(palmar).tolist(),
                           fingers_axis_body=torso.inv().apply(hand['metacarpal']).tolist(), digits=digits,
                           fan_rad=max(bearing) - min(bearing), natural_fan_order=all(a + .05 >= b for a, b in zip(bearing, bearing[1:])),
                           elbow_body_m=local(positions[f'{side}_elbow_link']).tolist(),
                           forearm_axis_body=torso.inv().apply(unit(positions[f'{side}_wrist_yaw_link'] - positions[f'{side}_elbow_link'])).tolist())
    upper, lower = hands['left'], hands['right']
    displacement = np.asarray(lower['palm_body_m']) - upper['elbow_body_m']
    return dict(t=float(frame['t']), shoulder_width_m=width, hands=hands,
                lower_palm_minus_upper_elbow_m=displacement.tolist(),
                palm_height_difference_m=upper['palm_body_m'][2] - lower['palm_body_m'][2],
                basis_status='CURRENT_NATIVE_MCP_RIGID_BASIS_NOT_LEGACY_PHYSICAL_FLEX_CALIBRATION')


def measurements(frame, spec):
    derived = geometry(frame, spec)  # validate before native helpers normalize their axes
    row = native_measurements(frame, spec)
    row['tree211'] = derived
    return row


def form_terms(value, criteria):
    c, left, right = criteria, value['hands']['left'], value['hands']['right']
    opened = lambda hand: all(hand['digits'][d]['curvature_deg'] <= c['finger_curvature_max_deg']
                             and hand['digits'][d]['reach_ratio'] >= c['finger_reach_min']
                             for d in ('index', 'middle', 'ring', 'pinky'))
    gap = np.asarray(value['lower_palm_minus_upper_elbow_m'])
    return dict(
        upper_four_fingers_open=opened(left),
        upper_thumb_open=left['digits']['thumb']['curvature_deg'] <= c['thumb_curvature_max_deg']
                         and left['digits']['thumb']['reach_ratio'] >= c['thumb_reach_min'],
        upper_fingers_fanned=left['fan_rad'] >= c['upper_fan_min_rad'] and left['natural_fan_order'],
        upper_fingers_upright=left['fingers_axis_body'][2] >= c['upper_fingers_up_min'],
        upper_palm_vertical=abs(left['palm_normal_body'][2]) <= c['upper_palm_vertical_max'],
        upper_palm_forward_or_inward=max(left['palm_normal_body'][0], -left['palm_normal_body'][1]) >= c['upper_palm_forward_or_inward_min'],
        upper_forearm_upright=left['forearm_axis_body'][2] >= c['upper_forearm_up_min'],
        upper_hand_own_side=left['palm_body_m'][1] >= c['upper_side_min_m'],
        lower_four_fingers_open=opened(right),
        lower_palm_down=-right['palm_normal_body'][2] >= c['lower_palm_down_min'],
        lower_fingers_across=right['fingers_axis_body'][1] >= c['lower_fingers_across_min'],
        lower_forearm_horizontal=abs(right['forearm_axis_body'][2]) <= c['lower_forearm_vertical_max'],
        lower_forearm_across=right['forearm_axis_body'][1] >= c['lower_forearm_across_min'],
        hands_at_different_heights=c['height_difference_min_m'] <= value['palm_height_difference_m'] <= c['height_difference_max_m'],
        lower_hand_near_upper_elbow=np.linalg.norm(gap[:2]) <= c['support_horizontal_gap_max_m'],
        lower_hand_below_upper_elbow=-c['support_below_max_m'] <= gap[2] <= c['support_above_max_m'],
        upper_hand_in_front=c['front_min_m'] <= left['palm_body_m'][0] <= c['front_max_m'],
        lower_hand_in_front=c['front_min_m'] <= right['palm_body_m'][0] <= c['front_max_m'])


def score(rows, criteria, joint_limits):
    if len(rows) < 2:
        return dict(outcome='NOT_EVALUABLE', physical_checks_pass=False, reason='Insufficient measured frames')
    def finite(value):
        if isinstance(value, dict):
            return all(finite(item) for item in value.values())
        if isinstance(value, (list, tuple, np.ndarray)):
            return all(finite(item) for item in value)
        if isinstance(value, (int, float, np.number)):
            return bool(np.isfinite(value))
        return True
    # The shared legacy helper validates centers/joints/time. Validate the entire
    # new measurement record as well: Python min/max can otherwise hide later NaN.
    if not finite(rows) or not finite(joint_limits):
        return dict(outcome='NOT_EVALUABLE', physical_checks_pass=False, reason='Nonfinite measured fields')
    for row in rows:
        for hand in (row, row['left']):
            quaternion = np.asarray(hand['hand_quaternion_xyzw'], float)
            if quaternion.shape != (4,) or np.linalg.norm(quaternion) < 1e-7:
                return dict(outcome='NOT_EVALUABLE', physical_checks_pass=False, reason='Degenerate measured orientation')
    times, physical = _two_hand_trace(rows, criteria, joint_limits)
    if physical.get('outcome') == 'NOT_EVALUABLE':
        return {**physical, 'physical_checks_pass': False}
    separation = min(row['hands_separation_m'] for row in rows)
    physical['physical']['hand_and_forearm_nonpenetration'] = separation >= -criteria['hands_penetration_max_m']
    checks = [form_terms(row['tree211'], criteria) for row in rows]
    good = np.asarray([all(value.values()) for value in checks])
    # Entire final hold is scored. No best-window selection or action labels enter this decision.
    first = max(0, int(np.searchsorted(times, times[-1] - criteria['form_hold_s'], side='right') - 1))
    final = np.arange(len(times)) >= first
    enough = times[-1] - times[first] >= criteria['form_hold_s'] - 1e-8
    form = bool(enough and good[final].all() and physical['final_ok'])
    passed = bool(all(physical['physical'].values()))
    return dict(version=VERSION, outcome='PASS' if form and passed else 'FAIL', physical_checks_pass=passed,
                physical=physical, final_form_hold_pass=form, final_form_terms={key: bool(all(value[key] for value, keep in zip(checks, final) if keep))
                                                                            for key in checks[0]},
                frames_with_form=int(good.sum()), total_measured_frames=len(rows),
                minimum_hand_forearm_separation_m=float(separation), source_persona='N/A',
                broad_TID_TREE_validity='NOT_EVALUATED_ALTERNATIVE_VALID_FORMS_NOT_REJECTED',
                scope='Source-derived visible manual-form development task only; not a full sign recognizer or source trajectory score.')
