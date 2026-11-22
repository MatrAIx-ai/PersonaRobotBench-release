"""Additional reviewed maximum-distance task predicates over saved measurements.

The previous official policy left these contracts at their original thresholds.
Their distance factor is relative to the original bound; the historical four
adapters apply the same relative factor to the previous 1/16 policy. Ordered signs
and gestures are re-evaluated by their exact frozen CPU checker; no robot action,
physics, lower movement bound, angle, target box, force or safety limit changes.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
import types

BASE = None
FACTOR = .5
ROOT = Path(__file__).resolve().parents[1]
HEADPHONE_RULE_SHA = '9c7a910dee340d80cf83bcaa00ffe32c766e57e0a070caf8335bde3e44102fa6'
HEADPHONE_PREP_SHA = '8d59aa20e3993f5ed19c0ef06050d71c875ea0abfe6c99d1d7aae012aa388a97'
SIGN_KEYS = {
    'two_hand_lower': ('together_max_m',),
    'sister201_paired_fingers_chin_then_rise': ('contact_lateral_max_m', 'horizontal_drift_max_m',
                                             'inactive_hand_max_m', 'paired_joint_separation_max_m'),
    'tree211_upright_over_cross_forearm': ('support_horizontal_gap_max_m', 'support_below_max_m', 'support_above_max_m'),
    'location_hold': ('near_body_max_m',),
}
GESTURE_KEYS = {
    'thumb_up': ('hold_motion_max_m',), 'thumb_down': ('hold_motion_max_m',),
    'victory': ('hold_motion_max_m',), 'ok': ('hold_motion_max_m', 'pinch_max_m'),
    'hush': ('hold_motion_max_m', 'mouth_max_m'),
    'flick_hair': ('head_reach_max_m',), 'snap': ('snap_pinch_max_m',),
}
ADAPTERS = ('sign_extended_distance', 'ntu_gesture_distance', 'headphone_puton_distance')


def configure(helper, factor=.5):
    global BASE, FACTOR
    if type(factor) not in (int, float) or not math.isfinite(factor) or not 0 < factor <= .5:
        raise ValueError('Extra distance factor must be positive and at most one half')
    BASE, FACTOR = helper, factor


def require(value, message):
    if not value:
        raise BASE.Unsupported(message)


def threshold(name, value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            'Nonpositive/nonfinite maximum distance: ' + name)
    return dict(name=name, unit='m', original_threshold=value, previous_threshold=value,
                new_threshold=value * FACTOR, relative_to_previous_factor=FACTOR,
                independent_factor_justification=False,
                rationale='Existing upper-distance acceptance predicate; previous policy left this contract unchanged.',
                margin_scope='Full original temporal checker re-evaluated; no single minimum-distance shortcut.')


def sign_contract(run, inputs):
    folder = Path(run['evidence']['protocol']).parent
    protocol = inputs.read(run['evidence']['protocol'], historical=True)
    contract_path = folder/'job/configs/tasks'/Path(protocol['contract_source_path']).name
    contract = inputs.read(contract_path, protocol['contract_sha256'])
    require(protocol.get('clip_id') == run['clip_id'], 'Foreign sign protocol')
    return folder, protocol, contract


def extra_adapter(run, inputs, dataset):
    if dataset in ('autsl', 'wlasl'):
        _, _, contract = sign_contract(run, inputs)
        keys = SIGN_KEYS.get(contract.get('family'))
        return 'sign_extended_distance' if keys and all(k in contract['criteria'] for k in keys) else None
    if dataset == 'ntu120':
        if run.get('native_family') == 'g1_gesture' or 'task_score' in run.get('evidence', {}):
            return 'ntu_gesture_distance'
        ev = run.get('evidence', {})
        if 'recording' in ev:
            config = inputs.read(Path(ev['recording'])/'checker_config.json', historical=True)
            return 'headphone_puton_distance' if config.get('task_group_id') == 'headphone_put_on' else None
    return None


def sign_extended_distance(run, inputs):
    folder, protocol, contract = sign_contract(run, inputs)
    family, criteria = contract['family'], contract['criteria']
    chosen = SIGN_KEYS.get(family)
    require(chosen is not None, 'Unreviewed extended sign family')
    job = folder/'job'
    sources = protocol['frozen_source_hashes']
    modules = {}
    def module(stem):
        if stem in modules:
            return modules[stem]
        path = job/'scripts'/f'{stem}.py'
        key = 'scripts/' + stem + '.py'
        require(key in sources, 'Extended sign source is not frozen: ' + key)
        raw = inputs.raw(path, sources[key])
        result = BASE.cpu_module(raw, path, modules)
        modules[stem] = result
        return result
    module('components_sign_humanoid_kinematics')
    metric = module('components_sign_humanoid_metrics')
    if family == 'sister201_paired_fingers_chin_then_rise':
        module('sign_tree211'); scorer = module('sign_sister201').score
    elif family == 'tree211_upright_over_cross_forearm':
        scorer = module('sign_tree211').score
    else:
        mapping = {'two_hand_lower': 'score_two_hand_lower', 'location_hold': 'score_location_hold'}
        require(family in mapping, 'Generic sign family lacks its reviewed frozen scorer')
        scorer = getattr(metric, mapping[family])
    verification = inputs.read(folder/'episode/verification.json', historical=True)
    rows = inputs.read(folder/'episode/measurements.json', historical=True)
    limits = verification['joint_limits_rad']
    original = verification['scoring']
    baseline = scorer(rows, criteria, limits)
    for field in ('outcome', 'checks', 'scope', 'final_form_terms', 'physical_checks_pass'):
        require(baseline.get(field) == original.get(field), 'Extended sign original checker mismatch: ' + field)
    altered = copy.deepcopy(criteria)
    details = []
    for key in chosen:
        require(key in criteria, 'Missing reviewed distance criterion: ' + key)
        details.append(threshold(key, criteria[key])); altered[key] *= FACTOR
    changed = scorer(rows, altered, limits)
    require(changed.get('outcome') in ('PASS', 'FAIL'), 'Extended sign checker cannot evaluate saved measurements')
    checks_key = 'final_form_terms' if family == 'tree211_upright_over_cross_forearm' else 'checks'
    return dict(adapter='sign_extended_distance', family=family, thresholds=details,
                original_recomputation='Complete exact frozen sign checker reproduced before changing distances',
                original_checks=baseline.get(checks_key), modified_checks=changed.get(checks_key),
                original_checker_success=baseline['outcome']=='PASS', modified_checker_success=changed['outcome']=='PASS',
                original_checker_output=baseline, modified_checker_output=changed,
                measurement_frames=len(rows), safety_and_semantic_non_distance_clauses_unchanged=True)


def ntu_gesture_distance(run, inputs):
    ev = run['evidence']; prepared = inputs.read(ev['prepared'], historical=True)
    path, raw = BASE.pinned_suffix(prepared, '/scripts/v2d_g1_gesture_score.py', inputs)
    module = BASE.cpu_module(raw, path)
    stored = inputs.read(ev['task_score'], historical=True)
    folder = Path(ev['verification']).parent
    verification = inputs.read(ev['verification'], historical=True)
    trace = inputs.read(folder/'trace.json', historical=True)
    events = inputs.read(folder/'events.json', historical=True)
    gesture = verification['gesture']
    require(verification.get('clip') == run['clip_id'] and stored['gesture'] == gesture, 'Foreign gesture identity')
    require(gesture in GESTURE_KEYS, 'Unreviewed NTU gesture family')
    baseline = module.score(trace, gesture, events)
    require(baseline == stored, 'Original NTU gesture checker does not reproduce exact saved output')
    module.THRESHOLDS = copy.deepcopy(module.THRESHOLDS)
    details = []
    for key in GESTURE_KEYS[gesture]:
        details.append(threshold(key, module.THRESHOLDS[key])); module.THRESHOLDS[key] *= FACTOR
    changed = module.score(trace, gesture, events)
    require(changed['outcome'] in ('PASS', 'FAIL'), 'NTU checker cannot evaluate saved measurements')
    return dict(adapter='ntu_gesture_distance', family=gesture, thresholds=details,
                original_recomputation='Complete exact frozen NTU gesture checker output reproduced',
                original_checks=baseline['checks'], modified_checks=changed['checks'],
                original_checker_success=baseline['outcome']=='PASS', modified_checker_success=changed['outcome']=='PASS',
                original_checker_output=baseline, modified_checker_output=changed,
                checker_sha256=BASE.digest(raw), checker_source=str(path), measurement_frames=len(trace),
                safety_and_semantic_non_distance_clauses_unchanged=True)


def headphone_puton_distance(run, inputs):
    folder = Path(run['evidence']['recording']); job = folder.parents[2]
    config = inputs.read(folder/'checker_config.json', historical=True)
    require(config['task_group_id'] == 'headphone_put_on', 'Only final put-on wear distance is applicable')
    prepared = inputs.read(job/'prepared.json', historical=True)
    rule = 'success_check/rules/test_headphone_position.py'
    preprocessing = 'success_check/preprocessing/headphone_position.py'
    raw = inputs.raw(ROOT/rule, HEADPHONE_RULE_SHA)
    inputs.raw(ROOT/preprocessing, HEADPHONE_PREP_SHA)
    data = inputs.read(folder/'scorer_input.json', historical=True)
    verification = inputs.read(folder/'verification.json', historical=True)
    distances = []
    for frame in data['final_window']:
        signal = frame['measurements']['earcup_distances']
        require(signal['unit']=='m' and signal['valid'], 'Invalid headphone distance')
        values = signal['value']; BASE.finite(values)
        require(len(values)==2 and min(values)>=0, 'Invalid earcup pair')
        distances.append(values)
    limit = config['target_rules']['scene_relation']['earcup_distances']['wear_distance_max_m']
    fn = BASE.rule_function(raw, job/rule, 'test_final_position')
    state = types.SimpleNamespace(putting_on=True, final_distances=distances, maximum_worn_distance=limit)
    baseline = BASE.assertion(fn,state)
    require(baseline == BASE.plain_checks(verification['scoring']['checks'])['test_final_position'],
            'Original headphone final-position predicate mismatch')
    state.maximum_worn_distance = limit * FACTOR
    changed = BASE.assertion(fn,state)
    detail = threshold('wear_distance_max_m',limit)
    detail.update(observed=max(max(v) for v in distances), original_window_samples=len(distances))
    return dict(adapter='headphone_puton_distance', thresholds=[detail],
                original_recomputation='Exact final-position predicate reproduced on original final window',
                original_checks={'test_final_position':baseline}, modified_checks={'test_final_position':changed},
                original_checker_success=baseline, modified_checker_success=changed,
                checker_source=str(job/rule), checker_sha256=BASE.digest(raw),
                safety_and_semantic_non_distance_clauses_unchanged=True)
