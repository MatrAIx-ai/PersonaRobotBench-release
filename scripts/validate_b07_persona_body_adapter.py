"""Coordinate invariance, anti-leakage and source-consistency qualification.

Synthetic violations below test software only. They are never represented as
physical robot controls, actual user behavior, or validated persona outcomes.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_bridge.body_features import derived_trace, LANDMARKS
from persona_bridge.v2d import V2DHandoff
from persona_bridge.v2d_criteria import FrozenV2DCriteria, freeze_support_criteria, measure_trace, score_v2d_episode


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    a = p.parse_args()
    out = a.calibration
    traces = {t['binding']['sample_id']: t for f in out.glob('*.trace.private.json') for t in [read(f)]}
    sample = traces[sorted(traces)[0]]
    points = {key: np.asarray([frame['joints'][key] for frame in sample['frames']]) for key in LANDMARKS}
    times = np.asarray([f['time_s'] for f in sample['frames']])
    rng = np.random.default_rng(137)
    rotation = Rotation.random(len(times), random_state=rng).as_matrix()
    translation = rng.normal(size=(len(times), 3))*10
    scale = 2.718
    transformed = {key: scale*np.einsum('nij,nj->ni', rotation, value)+translation
                   for key, value in points.items()}
    kwargs = dict(height_evidence={'method':'software_invariance_fixture_only'}, binding=sample['binding'],
        kind='released_motion', source_sha256=sample['measurement_provenance']['source_sha256'],
        extractor='synthetic_rigid_transform_of_an_actual_independent_source_trace')
    baseline = derived_trace(points, times, reference_height_m=1., **kwargs)
    rotated = derived_trace(transformed, times, reference_height_m=scale, **kwargs)
    maximum_error = max(abs(np.asarray(f['joints'][key])-g['joints'][key]).max()
        for f, g in zip(baseline['frames'], rotated['frames']) for key in LANDMARKS)
    assert maximum_error < 1e-12
    negative = []
    def reject(label, call):
        try: call()
        except ValueError: negative.append(label)
        else: raise AssertionError('Invalid input admitted: '+label)
    reject('nonpositive_reference_height', lambda: derived_trace(points,times,reference_height_m=0.,**kwargs))
    collapsed = copy.deepcopy(points); collapsed['right_shoulder'] = collapsed['left_shoulder'].copy()
    reject('degenerate_anatomical_baseline',lambda:derived_trace(collapsed,times,reference_height_m=1.,**kwargs))
    gaps = times.copy();gaps[len(gaps)//2:] += 1.
    reject('observation_gap_not_interpolated',lambda:derived_trace(points,gaps,reference_height_m=1.,**kwargs))
    old = read(a.root/'outputs/v2d_tasks/b07_source_handoff_20261106_02/clip_464/policy_input.json')
    handoff = V2DHandoff(json.dumps(old, sort_keys=True))
    admitted = [traces[x['support_id']] for x in old['support'] if x['support_id'] in traces]
    contaminated = copy.deepcopy(admitted)
    contaminated[0]['binding']['sample_id'] = old['binding']['query_id']
    reject('assigned_query_not_admitted_as_support',lambda:freeze_support_criteria(handoff,
        feature='left_wrist_vertical_range',support_traces=contaminated))
    duplicated = admitted+[admitted[0]]
    reject('duplicate_support_not_counted_twice',lambda:freeze_support_criteria(handoff,
        feature='left_wrist_vertical_range',support_traces=duplicated))
    criteria = read(out/'clip_464.criteria_candidate.private.json')
    actual = read(out/'robot_464_retrospective_diagnostic/trace.private.json')
    def score(trace):
        return score_v2d_episode(FrozenV2DCriteria(json.dumps(criteria,sort_keys=True)),handoff,
            trace,task_success=None,task_checker_evidence=None)
    wrong_protocol = copy.deepcopy(actual)
    wrong_protocol['measurement_provenance']['sampling_protocol'] = 'native_unmatched_rate'
    assert score(wrong_protocol)['persona_status']=='NOT_EVALUATED'
    missing = copy.deepcopy(actual);del missing['measurement_provenance']['frame_transform']
    assert score(missing)['persona_status']=='NOT_EVALUATED'
    violation = copy.deepcopy(actual)
    maximum = max(r['maximum'] for r in criteria['constraints'])
    violation['frames'][0]['joints']['left_wrist'][1] = maximum+10
    violation_result = score(violation)
    assert violation_result['persona_status']=='FAIL'
    # Repeatability is a source-support diagnostic, not a claim that observed
    # min/max ranges identify a user across actions or embodiments.
    consistency = []
    for f in sorted(out.glob('clip_*.criteria_candidate.private.json')):
        c = read(f)
        ids = [x['sample_id'] for x in c['constraints'][0]['evidence']]
        values = np.asarray([[measure_trace(traces[sid],r['feature']) for r in c['constraints']] for sid in ids])
        loo = []
        for i,sid in enumerate(ids):
            train = np.delete(values,i,axis=0)
            loo.append(dict(support_id=sid,within_other_support_range=bool(
                ((values[i]>=train.min(0))&(values[i]<=train.max(0))).all())))
        foreign = [trace for trace in traces.values() if trace['binding']['user_id']!=c['binding']['user_id']]
        foreign_values = np.asarray([[measure_trace(t,r['feature']) for r in c['constraints']] for t in foreign])
        lower = np.asarray([r['minimum'] for r in c['constraints']]);upper=np.asarray([r['maximum'] for r in c['constraints']])
        fraction = float(((foreign_values>=lower)&(foreign_values<=upper)).all(axis=1).mean())
        consistency.append(dict(id=int(f.name.split('.')[0].split('_')[1]),
            leave_one_independent_support_out=loo,
            heldout_support_consistency_fraction=float(np.mean([x['within_other_support_range'] for x in loo])),
            other_user_support_count=len(foreign),other_user_support_inside_range_fraction=fraction,
            interpretation='Exploratory source-only range overlap; action/object confounded, not identity discrimination validation'))
    result=dict(schema='b07_persona_body_adapter_qualification.v1',
        coordinate_invariance_maximum_error=maximum_error, rejected_invalid_inputs=negative,
        mismatched_sampling_and_missing_transform_not_evaluated=True,
        synthetic_software_violation_detected=True, synthetic_violation_is_physical_control=False,
        actual_measured_state_adapter_executed=True, historical_persona_scores_modified=False,
        source_consistency=consistency,
        calibrated_geometric_measurement_adapter=True, benchmark_persona_validated=False,
        Persona='UNVERIFIED',new_model_calls=0,new_physics_steps=0,
        source_file_sha256=sha(__file__),
        remaining=['Prospective criteria freeze','Actual matched behavioral controls',
            'Identity specificity and action/object/observation confound validation'])
    with (out/'adapter_qualification.private.json').open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='source_consistency'}))


if __name__=='__main__':main()
