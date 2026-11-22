"""CPU checker for the authored ARCTIC 402 and 403 articulation subaction.

The contract is the frozen file under success_check/configs/b05_authored_use. The
target is a declared authored subaction: open the moving part by physical contact
and keep it open through the fixed final window. It is not the full source recording
and does not validate source use semantics or a source persona.

The checker reads only measured trace rows: hinge readback, per-pair hand contact on
the moving part, base pose and base clearance. A passive hinge cannot pass, because
excursion gained without measured hand contact on the moving part fails, and
compare_ablation() also compares the actual lid state against a matched run with
hand-object contact filtered out. No SDK, model or source trajectory is used.

The pinch quality gate is not part of this outcome, because a pinch is not what this
opening-by-contact subaction does and both scripted positives are PASS with quality FAIL.
It stays recorded as a diagnostic. This is a declared waiver for a reviewer to accept or reject.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'arctic.b05_authored_articulation_subaction/2'
RESULT_LABEL = 'authored articulation subaction; source use semantics NOT_VALIDATED'
TARGET_NAME = 'open_articulated_part_by_contact'
CRITERIA = {'initial_closed_max_rad', 'open_min_excursion_rad', 'final_window_rows', 'final_window_min_span_s',
            'max_gap_s', 'max_final_window_hinge_speed_rad_s', 'min_hand_contact_force_N', 'min_hand_contact_s',
            'joint_limit_tolerance_rad', 'max_base_rotation_rad', 'max_base_clearance_m'}
SETTLE_PHASE = 'initial_settle'


class UseContractIssue(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise UseContractIssue(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def validate_contract(contract):
    """Require every number explicitly; there are no defaults to fall back on."""
    _require(isinstance(contract, dict) and contract.get('schema_version') == SCHEMA, 'Unknown use-contract schema')
    _require(contract.get('result_label') == RESULT_LABEL, 'The result label must stay declared')
    _require(contract.get('target', {}).get('name') == TARGET_NAME and
             contract['target'].get('kind') == 'declared_authored_articulation_subaction_not_full_source_sequence',
             'The target must be the declared authored subaction')
    _require(contract.get('source_persona_outcome') == 'NOT_VALIDATED', 'Source persona must stay NOT_VALIDATED')
    limits, criteria = contract.get('independent_joint_limits'), contract.get('criteria')
    _require(isinstance(limits, dict) and _number(limits.get('lower_rad')) and _number(limits.get('upper_rad')) and
             limits['lower_rad'] < limits['upper_rad'] and
             limits.get('basis') == 'independent_object_asset_limits_not_query_motion', 'Independent joint limits are required')
    _require(isinstance(criteria, dict) and set(criteria) == CRITERIA and all(_number(v) for v in criteria.values()),
             'Every numeric criterion must be supplied')
    _require(type(criteria['final_window_rows']) is int and criteria['final_window_rows'] >= 2, 'Invalid final window')
    _require(limits['lower_rad'] <= criteria['initial_closed_max_rad'] < criteria['open_min_excursion_rad'] <= limits['upper_rad'],
             'Closed band and opening threshold must be disjoint inside the asset limits')
    _require(all(criteria[k] > 0 for k in CRITERIA), 'Criteria must be positive')
    _require(isinstance(contract.get('criteria_meaning', {}).get('max_base_rotation_rad'), str),
             'The base rotation limit must state what it measures')
    gate = contract.get('physical_quality_gate')
    _require(isinstance(gate, dict) and gate.get('part_of_outcome') is False and isinstance(gate.get('reason'), str) and
             isinstance(gate.get('waiver_state'), str), 'The quality gate waiver must stay declared')
    for key in ('moving_body_suffix', 'base_body_suffix', 'joint_name'):
        _require(isinstance(contract.get('binding', {}).get(key), str), 'Explicit joint and body binding is required')
    return copy.deepcopy(contract)


def _bodies(contract, object_bodies):
    binding = contract['binding']
    moving = [b for b in object_bodies if b.endswith(binding['moving_body_suffix'])]
    base = [b for b in object_bodies if b.endswith(binding['base_body_suffix'])]
    _require(len(object_bodies) == 2 and len(moving) == 1 and len(base) == 1 and moving != base,
             'Exactly one moving part and one base body are required')
    return moving[0], base[0]


def _hand_force_on(row, body, base_body):
    pairs = (row['explicit_hand_body_base_contact_patches'] if body == base_body
             else row['explicit_hand_body_other_part_contact_patches'][body])
    _require(isinstance(pairs, dict) and pairs, 'Measured hand pairs are missing')
    total = 0.
    for patch in pairs.values():
        _require(_number(patch.get('normal_force_N')) and patch['normal_force_N'] >= 0, 'Invalid measured pair force')
        total += patch['normal_force_N']
    return total


def _rotation_angle(q_ref, q):
    """Total rotation angle between two wxyz unit quaternions, about any axis."""
    dot = abs(sum(a*b for a, b in zip(q_ref, q)))
    return 2*math.acos(min(1., dot))


def _sample(row, moving, base):
    angles = row.get('passive_object_joint_positions_rad')
    _require(isinstance(angles, list) and len(angles) == 1 and _number(angles[0]), 'Measured hinge readback is missing')
    _require(_number(row.get('t')), 'Measured time is missing')
    part = row['support_object_part_measurements'][base]
    _require(_number(part.get('clearance_m')), 'Measured base clearance is missing')
    return dict(t=row['t'], angle=angles[0], hand_force=_hand_force_on(row, moving, base),
                base_force=_hand_force_on(row, base, base), base_q=row['bodies'][base]['quaternion_wxyz'],
                clearance=part['clearance_m'], valid=row.get('contact_measurements_valid') is True,
                phase=row.get('phase'))


def score_rows(contract, rows, object_bodies):
    """Score the whole measured episode against one frozen contract."""
    contract = validate_contract(contract)
    criteria, limits = contract['criteria'], contract['independent_joint_limits']
    moving, base = _bodies(contract, object_bodies)
    samples = [_sample(row, moving, base) for row in rows]
    _require(len(samples) > criteria['final_window_rows'], 'Too few measured rows')
    times = [s['t'] for s in samples]
    _require(all(b > a for a, b in zip(times, times[1:])), 'Measured times must increase')
    settled = [i for i, s in enumerate(samples) if s['phase'] == SETTLE_PHASE]
    _require(settled and settled == list(range(len(settled))), 'A leading settle phase is required')
    start = samples[settled[-1]]
    excursion = [s['angle']-start['angle'] for s in samples]
    control = range(settled[-1]+1, len(samples))
    _require(len(control) > criteria['final_window_rows'], 'Too few measured rows after settle')
    final = samples[-criteria['final_window_rows']:]
    final_excursion = excursion[-criteria['final_window_rows']:]
    speeds = [abs(b['angle']-a['angle'])/(b['t']-a['t']) for a, b in zip(final, final[1:])]
    crossing = next((i for i in control if excursion[i] >= criteria['open_min_excursion_rad']), None)
    contact_s, departure = 0., None
    if crossing is not None:
        departure = max((i for i in range(settled[-1], crossing) if excursion[i] <= criteria['initial_closed_max_rad']), default=None)
        if departure is not None:
            for i in range(departure+1, crossing+1):
                if samples[i]['hand_force'] >= criteria['min_hand_contact_force_N']:
                    contact_s += samples[i]['t']-samples[i-1]['t']
    tolerance = criteria['joint_limit_tolerance_rad']
    base_rotation = max(_rotation_angle(start['base_q'], samples[i]['base_q']) for i in control)
    checks = {
        'started_closed': abs(start['angle']-limits['lower_rad']) <= criteria['initial_closed_max_rad'],
        'all_angles_within_asset_limits': all(limits['lower_rad']-tolerance <= s['angle'] <= limits['upper_rad']+tolerance for s in samples),
        'no_observation_gap': max(b-a for a, b in zip(times, times[1:])) <= criteria['max_gap_s']+1e-9,
        'contact_measurements_valid': all(s['valid'] for s in samples),
        'opened_through_measured_hand_contact': crossing is not None and contact_s+1e-9 >= criteria['min_hand_contact_s'],
        'final_window_open': min(final_excursion) >= criteria['open_min_excursion_rad'],
        'final_window_span': final[-1]['t']-final[0]['t'] >= criteria['final_window_min_span_s'],
        'final_window_at_rest': max(speeds) <= criteria['max_final_window_hinge_speed_rad_s'],
        'base_stayed_on_table_in_final_window': max(s['clearance'] for s in final) <= criteria['max_base_clearance_m'],
        'base_rotation_within_limit': base_rotation <= criteria['max_base_rotation_rad'],
    }
    outcome = 'PASS' if all(checks.values()) else 'FAIL'
    return dict(
        schema_version='arctic.b05_use_subaction_score/2', status='READY_FOR_CHECKER', issues=[], task_outcome=outcome,
        result_label=RESULT_LABEL, scope=contract['target']['kind'],
        bound_config=dict(contract_sha256=canonical_sha256(contract), criteria=criteria, moving_body=moving, base_body=base),
        checks=checks,
        metrics=dict(settled_angle_rad=start['angle'], final_excursion_min_rad=min(final_excursion),
                     final_excursion_max_rad=max(final_excursion), peak_excursion_rad=max(excursion),
                     final_hinge_speed_max_rad_s=max(speeds), opening_contact_s=contact_s,
                     first_open_crossing_t_s=None if crossing is None else samples[crossing]['t'],
                     closed_band_departure_t_s=None if departure is None else samples[departure]['t'],
                     hand_force_on_moving_part_max_N=max(s['hand_force'] for s in samples),
                     hand_force_on_moving_part_final_min_N=min(s['hand_force'] for s in final),
                     hand_force_on_base_max_N=max(s['base_force'] for s in samples),
                     base_rotation_max_rad=base_rotation, base_clearance_final_max_m=max(s['clearance'] for s in final),
                     frames=len(samples), simulated_end_t_s=times[-1]),
        source_use_semantics_outcome='NOT_VALIDATED', source_persona_outcome='NOT_VALIDATED',
        designed_persona_outcome='N/A')


def score_trace(contract, trace_path, object_bodies):
    from arctic_trace_io import iter_trace
    # Stream: a parsed 9000-row trace costs about 1.5 GB, which crossed the 3 GiB worker guard on top of Kit.
    return score_rows(contract, iter_trace(Path(trace_path)), object_bodies)


def compare_ablation(contract, positive, ablated, *, positive_plan_sha256, ablated_plan_sha256):
    """Compare the actual lid state of a matched pair of runs, not only their labels."""
    criteria = validate_contract(contract)['criteria']
    p, a = positive['metrics'], ablated['metrics']
    checks = {
        'same_motor_plan': type(positive_plan_sha256) is str and positive_plan_sha256 == ablated_plan_sha256,
        'positive_passed': positive['task_outcome'] == 'PASS',
        'ablated_failed': ablated['task_outcome'] == 'FAIL',
        'ablated_had_no_hand_contact_on_moving_part': a['hand_force_on_moving_part_max_N'] == 0.,
        'ablated_had_no_hand_contact_on_base': a['hand_force_on_base_max_N'] == 0.,
        'ablated_lid_stayed_closed': a['peak_excursion_rad'] <= criteria['initial_closed_max_rad'],
        'lid_state_differs_by_at_least_the_opening_minimum':
            p['final_excursion_min_rad']-a['final_excursion_max_rad'] >= criteria['open_min_excursion_rad'],
    }
    return dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
                positive_final_excursion_min_rad=p['final_excursion_min_rad'],
                ablated_final_excursion_max_rad=a['final_excursion_max_rad'],
                ablated_peak_excursion_rad=a['peak_excursion_rad'])


def goals(number, sample_id, contract, config_sha256):
    """The model-visible part of the contract: no support table, diagnostics or plan."""
    contract = validate_contract(contract)
    return {'schema_version': 'arctic.b05_use_checker_goals/2', 'clip_id': number,
            'sample': copy.deepcopy(contract['sample']), 'task_group_id': contract['task_group_id'],
            'config_sha256': config_sha256, 'target': copy.deepcopy(contract['target']),
            'binding': copy.deepcopy(contract['binding']),
            'independent_joint_limits': copy.deepcopy(contract['independent_joint_limits']),
            'criteria': copy.deepcopy(contract['criteria']), 'criteria_meaning': copy.deepcopy(contract['criteria_meaning']),
            'physical_quality_gate': {'part_of_outcome': False, 'reason': contract['physical_quality_gate']['reason']},
            'task_rules': copy.deepcopy(contract['task_rules']),
            'scope': 'AUTHORED_TABLE_SUPPORTED_ARTICULATION_SUBACTION', 'numerical_thresholds_changed': False,
            'source_persona_outcome': 'NOT_VALIDATED'}


def task_overrides(number, object_name, goal):
    """Replace the grab wording in the shared task; skills and budgets stay shared."""
    criteria = goal['criteria']
    return {
        'key': f'v2d_clip{number}_authored_use',
        'task_semantics_version': 'arctic.b05_authored_use_task_semantics/2',
        'instruction': (f"Open the hinged moving part of the {object_name} with the mounted robot hand, through physical contact, "
            f"so that it is open at the end: the hinge excursion from its settled start must be at least {criteria['open_min_excursion_rad']:.4f} rad "
            'through the last measured rows after done. Read the hinge from passive_object_joint_positions_rad and the moving part '
            'as objects.cap. A grasp or a lift is not required, but measured hand contact on the moving part while it opens is. '
            "The final-window requirement is on the moving part's state: hand contact during the final window is allowed, "
            'and the moving part is free to move under gravity. '
            'The base must stay on the table, and its total rotation over the episode, including yaw on the table, must stay within '
            'max_base_rotation_rad. The object stays passive and moves only through physical contact. '
            'The frozen authored contract in success_criteria determines the outcome.'),
        'additional_physical_quality_criteria': None,
        'task_success_scope': {
            'authored_contract': 'open_articulated_part_by_contact', 'require_lift': False,
            'condition': ('Every check of the frozen authored contract must pass in the measured trace: started closed, joint limits, '
                          'valid measurements, opened through measured hand contact, open and at rest in the fixed final window, base on the table, '
                          'total base rotation within its limit. The pinch quality gate is not part of the outcome.'),
            'skill_postcondition_grants_task_success': False,
        },
    }
