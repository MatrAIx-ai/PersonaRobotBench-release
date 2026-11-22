"""CPU-only, fixed half-distance-tolerance sensitivity on the frozen 403 episodes.

Never runs a simulator/model, writes old artifacts, or searches a success rate.
Unsupported cases remain null. This is an exploratory intersection with the
original task, not a new validated standard or a source-persona measurement.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import copy
import csv
import hashlib
import json
import math
import subprocess
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'reports/v2d_offline_persona_20261114/criteria_evidence_final.json'
CATALOG_SHA = 'aabc07924c968d18b71e418a228ee1a391c29659c9c72a2ed942f102eaf0ba78'
FACTOR = 0.5
SIGN_KEYS = {
    'contact_lateral_max_m': 'Maximum radial offset from the declared body contact site; geometric proximity, not force.',
    'near_forearm_max_m': 'Maximum measured hand-to-forearm hull gap; only the existing exact-distance region.',
    'contact_max_m': 'Maximum measured inter-hand contact-region gap; penetration and handshape conditions unchanged.',
}
POLICY = dict(
    schema='v2d.task_half_distance_policy.v1', factor=FACTOR,
    scope='EXPLORATORY_RETROSPECTIVE_SENSITIVITY_NOT_VALIDATED_NEW_STANDARD',
    predeclared_before_sensitivity_measurements=True,
    exposure='Original development outcomes and some prior diagnostics were already known. Rules chosen by units and code semantics, not by strict outcomes.',
    rules={
        'free_walk': 'Only max_lateral_m, endpoint lateral drift after the original t>=2s cutoff.',
        'fixed_step': 'Only final feet sagittal offset tolerance; original normalized bound converted to metres using that episode measured leg length.',
        'drawer': 'Only max_range in metres over the original saved completion window; target_min/target_max/min_change unchanged.',
        'sign': SIGN_KEYS,
    },
    exclusions=['target coordinates/bands', 'minimum movements or clearances', 'angles', 'flow', 'mass',
                'coverage/uniformity/retention ratios', 'speeds', 'physical safety/penetration limits',
                'persona thresholds', 'unmapped custom scorers'],
    final_rule='original_task_success AND modified_distance_checker_success; original FAIL cannot become PASS',
    reference_positive_negative_revalidated=False,
    physical_validity='UNVALIDATED_AT_HALF_TOLERANCE; original qualified controls do not qualify the new threshold',
    target_success_rate=None, threshold_search=False, api_calls=0, simulations=0, replays=0)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bytes_at(path):
    path = Path(path)
    if path.is_file():
        return path.read_bytes()
    rel = path.resolve().relative_to(ROOT)
    return subprocess.check_output(['git', 'show', f'HEAD:{rel}'], cwd=ROOT, stderr=subprocess.DEVNULL)


class Unsupported(ValueError):
    pass


class Inputs:
    def __init__(self, historical=None):
        self.historical = historical or {}
        self.hashes = {}

    def raw(self, path, expected=None, historical=False):
        path = Path(path).resolve()
        if expected is None:
            expected = self.historical.get(str(path))
        if historical and expected is None:
            raise Unsupported(f'No historical payload hash: {path}')
        data = bytes_at(path)
        found = digest(data)
        if expected is not None and found != expected:
            raise Unsupported(f'Historical input hash mismatch: {path}')
        if str(path) in self.hashes and self.hashes[str(path)] != found:
            raise Unsupported(f'Input changed: {path}')
        self.hashes[str(path)] = found
        return data

    def read(self, path, expected=None, historical=False):
        return json.loads(self.raw(path, expected, historical))

    def verify(self):
        for path, expected in self.hashes.items():
            if digest(bytes_at(path)) != expected:
                raise Unsupported(f'Input changed after analysis: {path}')


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def finite(values):
    if not values or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        raise Unsupported('Missing/nonfinite numeric measurement')


def distance_row(name, threshold, observed, rationale, *, scope='exact original predicate'):
    finite([threshold, observed])
    if threshold <= 0:
        raise Unsupported('Distance tolerance must be positive')
    return dict(name=name, unit='m', original_threshold=threshold, new_threshold=FACTOR*threshold,
                observed=observed, original_margin=threshold-observed, new_margin=FACTOR*threshold-observed,
                original_predicate_pass=observed <= threshold, new_predicate_pass=observed <= FACTOR*threshold,
                measurement_scope=scope, rationale=rationale, independent_factor_justification=False)


def strict_joint(original, changed):
    if not isinstance(original, bool) or not isinstance(changed, bool):
        raise Unsupported('Nonboolean task outcome')
    return original and changed


def plain_checks(value):
    if isinstance(value, dict):
        return value
    return {r['name']: r['passed'] for r in value}


def rule_function(raw, filename, function):
    """Execute only the exact original assertion function, not package startup."""
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == function)
    code = ast.Module(body=[node], type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(code), str(filename), 'exec'), namespace)
    return namespace[function]


def assertion(fn, state):
    try:
        fn(state)
        return True
    except AssertionError:
        return False


def cpu_module(raw, filename, replacements=None):
    replacements = replacements or {}
    builtin = dict(vars(builtins))
    original_import = builtins.__import__
    def cpu_import(name, *args, **kwargs):
        if name in replacements:
            return replacements[name]
        if name.split('.')[0] in {'pxr', 'isaacsim', 'omni', 'torch'}:
            raise Unsupported('Native/GPU module import prohibited in CPU audit')
        return original_import(name, *args, **kwargs)
    builtin['__import__'] = cpu_import
    module = types.ModuleType('_frozen_cpu_' + digest(raw)[:12])
    module.__file__ = str(filename)
    module.__dict__['__builtins__'] = builtin
    exec(compile(raw, str(filename), 'exec'), module.__dict__)
    return module


def pinned_suffix(prepared, suffix, inputs):
    matches = [(Path(p), h) for p, h in prepared['input_sha256'].items() if p.endswith(suffix)]
    if len(matches) != 1:
        raise Unsupported('No unique frozen source: ' + suffix)
    p, h = matches[0]
    return p, inputs.raw(p, h)


def free_walk(run, inputs):
    ev = run['evidence']
    prepared = inputs.read(ev['prepared'], historical=True)
    path, raw = pinned_suffix(prepared, '/scripts/v2d_g1_walk_score.py', inputs)
    original = cpu_module(raw, path)
    verification = inputs.read(ev['verification'], historical=True)
    trace = inputs.read(Path(ev['verification']).parent/'trace.json', historical=True)
    stored = inputs.read(ev['task_score'], historical=True)
    baseline = original.score(trace, verification)
    if baseline['checks'] != stored['checks'] or baseline['outcome'] != stored['outcome']:
        raise Unsupported('Original walking checker does not reproduce saved checks')
    modified = cpu_module(raw, path)
    modified.THRESHOLDS = copy.deepcopy(original.THRESHOLDS)
    modified.THRESHOLDS['max_lateral_m'] *= FACTOR
    changed = modified.score(trace, verification)
    detail = distance_row('max_lateral_m', baseline['thresholds']['max_lateral_m'], baseline['metrics']['lateral_m'], POLICY['rules']['free_walk'])
    return dict(adapter='free_walk', thresholds=[detail], original_recomputation='all original walking checks reproduced',
                original_checks=baseline['checks'], modified_checks=changed['checks'],
                modified_checker_success=changed['outcome']=='PASS', checker_source=str(path), checker_sha256=digest(raw))


def fixed_step(run, inputs):
    ev = run['evidence']; folder = Path(ev['recording'])
    prepared = inputs.read(ev['prepared'], historical=True)
    rule_path, rule = pinned_suffix(prepared, '/success_check/rules/test_gait_stepping.py', inputs)
    prep_path, prep = pinned_suffix(prepared, '/success_check/preprocessing/gait_stepping.py', inputs)
    config = inputs.read(folder/'bound_config.json', historical=True)
    data = inputs.read(folder/'scorer_input.json', historical=True)
    verification = inputs.read(folder/'verification.json', historical=True)
    leg = data['initial']['measurements']['leg_length']['value']
    last = data['final_window'][-1]['measurements']['foot_positions']
    if last['unit'] != 'm' or not last['valid'] or data['initial']['measurements']['leg_length']['unit'] != 'm':
        raise Unsupported('Invalid original foot-position units/validity')
    ratio = config['target_rules']['scene_relation']['foot_positions']['final_stand_offset_max_leg_ratio']
    separation = abs(last['value']['left'][0] - last['value']['right'][0])
    finite([leg, ratio, separation])
    if leg <= 0:
        raise Unsupported('Invalid measured leg length')
    # This is the exact formula returned by the pinned original preprocessing.
    if b'final_offset=abs(separation[-1]) / leg' not in prep:
        raise Unsupported('Unreviewed normalized final-offset formula')
    fn = rule_function(rule, rule_path, 'test_final_stance_feet_together')
    baseline = assertion(fn, types.SimpleNamespace(final_offset=separation/leg, stand_max=ratio))
    expected = plain_checks(verification['scoring']['checks'])['test_final_stance_feet_together']
    if baseline != expected:
        raise Unsupported('Original final-stance predicate mismatch')
    changed = assertion(fn, types.SimpleNamespace(final_offset=separation/leg, stand_max=ratio*FACTOR))
    detail = distance_row('final_stance_sagittal_error_m', ratio*leg, separation, POLICY['rules']['fixed_step'])
    detail.update(measured_leg_length_m=leg, original_normalized_bound=ratio, new_normalized_bound=ratio*FACTOR)
    return dict(adapter='fixed_step', thresholds=[detail], original_recomputation='selected original predicate reproduced; other original task checks retained',
                original_checks={'test_final_stance_feet_together':baseline}, modified_checks={'test_final_stance_feet_together':changed},
                modified_checker_success=changed, checker_source=str(rule_path), checker_sha256=digest(rule), preprocessing_source=str(prep_path))


def drawer(run, inputs):
    # Identity-only terminal rechecks retain the original ERROR run metadata;
    # its protocol still points to the same episode's authenticated job bytes.
    folder = (Path(run['evidence']['recording']) if 'recording' in run['evidence']
              else Path(run['evidence']['protocol']).parent/'job/evidence')
    job = folder.parent
    prepared = inputs.read(run['evidence']['prepared'], historical=True)
    config = inputs.read(folder/'checker_config.json', historical=True)
    data = inputs.read(folder/'checker_input.json', historical=True)
    verification = inputs.read(folder/'verification.json', historical=True)
    if config['task_group_id'] != 'open_drawer':
        raise Unsupported('Not a displacement drawer task')
    source = 'success_check/rules/test_joint_position.py'
    rule_path = job/source; rule = inputs.raw(rule_path, prepared['source_files'][source])
    pre = 'success_check/preprocessing/shared/target_transition.py'
    inputs.raw(job/pre, prepared['source_files'][pre])
    target = next(iter(config['target_rules'].values()))['joint_position']
    frames = data['final_window']
    values = []
    for frame in frames:
        signal = frame['measurements']['joint_position']
        if signal['unit'] != 'm' or not signal['valid']:
            raise Unsupported('Drawer distance units/validity mismatch')
        values.append(signal['value'])
    finite(values)
    limit = target['max_range']
    fn = rule_function(rule, rule_path, 'test_stays_stable')
    baseline = assertion(fn, types.SimpleNamespace(positions=values, maximum_variation=limit))
    old = verification.get('task_checker', verification.get('scoring'))
    if baseline != plain_checks(old['checks'])['test_stays_stable']:
        raise Unsupported('Original drawer stability predicate mismatch')
    changed = assertion(fn, types.SimpleNamespace(positions=values, maximum_variation=limit*FACTOR))
    detail = distance_row('max_range_m', limit, max(values)-min(values), POLICY['rules']['drawer'])
    detail.update(original_window_samples=len(frames), window_start_s=frames[0]['t'], window_end_s=frames[-1]['t'],
                  target_min_unchanged=target['target_min'], target_max_unchanged=target['target_max'], min_change_unchanged=target['min_change'])
    return dict(adapter='drawer', thresholds=[detail], original_recomputation='selected original predicate reproduced on exact saved checker window; other task checks retained',
                original_checks={'test_stays_stable':baseline}, modified_checks={'test_stays_stable':changed}, modified_checker_success=changed,
                checker_source=str(rule_path), checker_sha256=digest(rule))


def dispatch_map(raw):
    for node in ast.walk(ast.parse(raw)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id=='scorer' for t in node.targets):
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and isinstance(value.func.value, ast.Dict):
                return {k.value:v.id for k,v in zip(value.func.value.keys,value.func.value.values)}
    raise Unsupported('Original SIGN scorer dispatch not found')


def sign_distance_values(rows, key, criteria, family=None, metric=None):
    if key == 'contact_lateral_max_m':
        points = criteria.get('contact_points') or ([criteria['contact_point']] if 'contact_point' in criteria else [])
        sites = ([criteria['contact_site']] if 'contact_site' in criteria
                 else [s['site'] for s in criteria.get('contact_sequence',[])])
        return [r['site_offsets'][site][point]['lateral_m'] for r in rows for site in sites for point in points]
    if key == 'near_forearm_max_m' and metric is not None:
        return [min(r['hand_regions_m'][f'{k}|forearm'] for k in metric.RIGHT_HAND_REGIONS) for r in rows]
    if key == 'contact_max_m':
        if family == 'two_hand_wrist_cross':return [r['wrists_gap_m'] for r in rows]
        if family == 'site_squeeze':return [r['hand_hull_distance_min_m'] for r in rows]
        if family in ('two_hand_rest','two_hand_high_rest'):
            return [r['hand_regions_m'][f"{criteria['contact_region']}|palm"] for r in rows]
        if family in ('two_hand_orbit_land','two_hand_depart'):
            return [r['hand_regions_m'][f"{criteria['contact_region']}|{criteria['base_region']}"] for r in rows]
        if family == 'two_hand_forearm_rest':
            return [min(r['hand_regions_m'][f'{g}|forearm'] for g in criteria['contact_regions']) for r in rows]
        if family == 'two_hand_palm_stroke':
            return [min(r['hand_regions_m'][f"{criteria['contact_region']}|{g}"] for g in criteria['base_regions']) for r in rows]
        if family == 'two_hand_arc_meet':
            return [r['hand_regions_m'][g] for r in rows for g in ('index_side|index_side','little_side|little_side')]
    return []  # Full temporal scorer is authoritative when a scalar reduction is not declared.


def sign(run, inputs):
    folder = Path(run['evidence']['protocol']).parent
    protocol = inputs.read(run['evidence']['protocol'], historical=True)
    job = folder/'job'
    contract = inputs.read(job/'configs/tasks'/Path(protocol['contract_source_path']).name, protocol['contract_sha256'])
    criteria = contract['criteria']; chosen = sorted(SIGN_KEYS.keys() & criteria.keys())
    if not chosen:
        raise Unsupported('No predeclared geometric distance tolerance; locations/minima/angles/handshape unchanged')
    sources = protocol['frozen_source_hashes']
    driver_path = job/'scripts/components_sign_humanoid.py'
    driver = inputs.raw(driver_path, sources['scripts/components_sign_humanoid.py'])
    mapping = dispatch_map(driver); family = contract.get('family')
    if family not in mapping:
        raise Unsupported('Custom SIGN scorer not supported by exact original generic dispatch: ' + str(family))
    kin_path = job/'scripts/components_sign_humanoid_kinematics.py'
    kin_raw = inputs.raw(kin_path, sources['scripts/components_sign_humanoid_kinematics.py'])
    kin = cpu_module(kin_raw, kin_path)
    metric_path = job/'scripts/components_sign_humanoid_metrics.py'
    metric_raw = inputs.raw(metric_path, sources['scripts/components_sign_humanoid_metrics.py'])
    metric = cpu_module(metric_raw, metric_path, {'components_sign_humanoid_kinematics':kin})
    verification = inputs.read(folder/'episode/verification.json', historical=True)
    stored = verification.get('scoring')
    if not stored:
        raise Unsupported('No completed original SIGN score; partial policy/physical failure retained')
    rows = inputs.read(folder/'episode/measurements.json', historical=True)
    scorer = getattr(metric, mapping[family]); limits = verification['joint_limits_rad']
    baseline = scorer(rows, criteria, limits)
    if (baseline.get('outcome') != stored.get('outcome') or baseline.get('checks') != stored.get('checks')
            or baseline.get('scope') != stored.get('scope')):
        raise Unsupported('Original generic SIGN scorer does not reproduce saved outcome/checks/scope; custom or incomplete adapter')
    changed_criteria = copy.deepcopy(criteria)
    details = []
    for key in chosen:
        limit = criteria[key]; finite([limit])
        if limit <= 0:
            raise Unsupported('Nonpositive SIGN maximum distance')
        changed_criteria[key] = limit*FACTOR
        values = sign_distance_values(rows, key, criteria, family, metric)
        detail = dict(name=key, unit='m', original_threshold=limit, new_threshold=limit*FACTOR,
                      rationale=SIGN_KEYS[key], independent_factor_justification=False,
                      margin_scope='Temporal task recomputed by complete original scorer, not by selecting an old successful contact.')
        if values:
            finite(values)
            detail.update(observed_min_m=min(values), observed_max_m=max(values),
                          nearest_sample_original_margin_m=limit-min(values), nearest_sample_new_margin_m=limit*FACTOR-min(values),
                          samples_within_original=sum(v<=limit for v in values), samples_within_half=sum(v<=limit*FACTOR for v in values),
                          sample_count=len(values), sample_scope='point/region-frame distance observations, including off-contact motion; not a whole-task scalar margin',
                          scalar_margin_is_task_success_margin=False)
        else:
            detail.update(measured_margin_m=None, numeric_reason='Regional/sequence temporal predicate has no single scalar task margin; complete checks and original numeric distance threshold retained.')
        details.append(detail)
    changed = scorer(rows, changed_criteria, limits)
    if changed.get('outcome') not in ('PASS','FAIL'):
        raise Unsupported('Modified checker not evaluable: ' + str(changed.get('reason')))
    return dict(adapter='sign', family=family, thresholds=details, original_recomputation='complete original pure-measurement scorer outcome/checks/scope reproduced',
                original_checks=baseline['checks'], modified_checks=changed['checks'],
                modified_checker_success=changed['outcome']=='PASS', checker_source=str(metric_path), checker_sha256=digest(metric_raw),
                scorer_function=mapping[family], measurement_frames=len(rows))


def scalar_inventory(value, prefix=''):
    out = []
    if isinstance(value, dict):
        for k,v in value.items():out.extend(scalar_inventory(v, f'{prefix}.{k}' if prefix else k))
    elif isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
        out.append(dict(parameter=prefix, original_value=value))
    return out


def historical_inputs(catalog_row, inputs):
    if not catalog_row['archives']:
        return {}
    archive = catalog_row['archives'][0]
    manifest = inputs.read(archive['manifest'], archive['manifest_sha256'])
    if manifest['clip_id'] != catalog_row['clip_id'] or Path(manifest['source_run_dir']).resolve() != Path(catalog_row['report']).parent.resolve():
        raise Unsupported('Foreign original archive')
    return {str(Path(r['original_path']).resolve()):r['source_sha256'] for r in manifest['files']}


def summarize(rows):
    datasets=[]
    for dataset in sorted({r['dataset'] for r in rows}):
        all_rows=[r for r in rows if r['dataset']==dataset]
        eligible=[r for r in all_rows if r['strict_task_success'] is not None]
        old=sum(r['task_success_original'] for r in eligible);new=sum(r['strict_task_success'] for r in eligible)
        datasets.append(dict(dataset=dataset, audited=len(all_rows), comparable_denominator=len(eligible),
                             original_pass_same_denominator=old, strict_pass_same_denominator=new,
                             original_rate_percent=100*old/len(eligible) if eligible else None,
                             strict_rate_percent=100*new/len(eligible) if eligible else None,
                             unsupported=len(all_rows)-len(eligible)))
    eligible=[r for r in rows if r['strict_task_success'] is not None]
    return dict(audited=len(rows), original_task_pass_all=sum(r['task_success_original'] for r in rows),
                comparable_denominator=len(eligible), original_pass_same_denominator=sum(r['task_success_original'] for r in eligible),
                strict_pass_same_denominator=sum(r['strict_task_success'] for r in eligible),
                unsupported=len(rows)-len(eligible), status=dict(Counter(r['status'] for r in rows)), by_dataset=datasets)


def audit(snapshot, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    write_new(out/'policy.json',POLICY)
    global_inputs=Inputs();catalog=global_inputs.read(CATALOG,CATALOG_SHA)
    snapshot_raw=global_inputs.raw(snapshot,catalog['snapshot_sha256'])
    selected=[r for r in csv.DictReader(snapshot_raw.decode().splitlines()) if r['valid']=='True']
    if len(selected)!=403 or len({r['clip_id'] for r in selected})!=403:raise ValueError('Expected exact frozen403 selection')
    inventory={r['clip_id']:r for r in catalog['rows']};rows=[]
    for source in selected:
        number=int(source['clip_id']);entry=inventory[number];inputs=Inputs()
        result=dict(clip_id=number,dataset=source['dataset'],task_success_original=source['task']=='True',
                    strict_task_success=None,status='UNSUPPORTED',source_run=source['report'],source_run_sha256=source['run_sha256'],
                    thresholds=[],rationale=None,criterion_mode=POLICY['scope'],positive_control_robustness='NOT_EVALUATED_AT_HALF_TOLERANCE')
        try:
            inputs.historical=historical_inputs(entry,inputs)
            run=inputs.read(source['report'],source['run_sha256'])
            if run['clip_id']!=number:raise Unsupported('Foreign snapshot run')
            root=Path(source['report']).parent
            if source['dataset']=='gait3d':
                detail=fixed_step(run,inputs) if 49<=number<=98 else free_walk(run,inputs)
            elif source['dataset'] in ('autsl','wlasl'):
                protocol=inputs.read(run['evidence']['protocol'],historical=True)
                contract=inputs.read(Path(run['evidence']['protocol']).parent/'job/configs/tasks'/Path(protocol['contract_source_path']).name,protocol['contract_sha256'])
                result['family']=contract.get('family','wrist_nod');result['original_numeric_parameters']=scalar_inventory(contract['criteria'])
                detail=sign(run,inputs)
            else:
                config_path=root/'job/task_config.json'
                if config_path.is_file():
                    config=inputs.read(config_path,historical=True)
                    result['family']=config.get('task_group_id');result['original_numeric_parameters']=scalar_inventory(config.get('target_rules',{}))
                else:
                    result['family']=run.get('metrics',{}).get('component_family') or run.get('native_family') or 'unmapped'
                if result['family']=='open_drawer':detail=drawer(run,inputs)
                else:raise Unsupported('No reviewed final-task maximum-distance adapter for this checker; targets, minima, non-distance units and physical/persona limits unchanged')
            result.update(detail)
            result.update(status='EVALUATED',strict_task_success=strict_joint(result['task_success_original'],detail['modified_checker_success']),
                          rationale='Exact fixed0.5 exploratory maximum-distance tolerance; no rate fitting. Original task and all unmodified conditions remain required.')
        except (Unsupported,ValueError,KeyError,TypeError,IndexError,OSError,subprocess.CalledProcessError,StopIteration) as exc:
            result.update(status='UNSUPPORTED',strict_task_success=None,rationale=f'{type(exc).__name__}: {exc}')
        try:inputs.verify()
        except Unsupported as exc:result.update(status='INPUT_CHANGED',strict_task_success=None,rationale=str(exc))
        result['input_sha256']=inputs.hashes
        write_new(out/f'clip{number}.json',result);rows.append(result)
        print(json.dumps(dict(clip_id=number,status=result['status'],adapter=result.get('adapter'))),flush=True)
    global_inputs.verify()
    summary=dict(schema='v2d.saved_task_tolerance_sensitivity.v1',policy=POLICY,counts=summarize(rows),rows=rows,
                 snapshot_sha256=digest(snapshot_raw),catalog_sha256=CATALOG_SHA,script_sha256=digest(Path(__file__).read_bytes()),
                 api_calls=0,simulations=0,replays=0,new_trials=0,original_reports_modified=False,
                 scope='Comparable-denominator exploratory sensitivity only; unsupported is null, not FAIL. Persona is not part of task counts.')
    write_new(out/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=audit(a.snapshot,a.out);print(json.dumps(result['counts'],indent=2))


if __name__=='__main__':main()
