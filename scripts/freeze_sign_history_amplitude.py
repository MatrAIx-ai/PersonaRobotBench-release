"""Freeze support-only amplitude candidates, without enabling primary persona scores.

Run before prospective native controls. No query track or robot result is read.
Existing task contracts and frozen persona rules remain byte-for-byte unchanged.
"""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = {214: ('active_vertical_range', 'active_frontal_path'),
            248: ('active_frontal_path',), 250: ('active_frontal_path',), 256: ('active_frontal_path',),
            294: ('active_lateral_range',), 296: ('active_lateral_range',),
            297: ('active_lateral_range',), 298: ('active_lateral_range',)}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, value):
    data = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f'Refusing to replace frozen candidate: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(data)


def main():
    from sign_history_amplitude import GATES, SCHEMA, WINDOW
    from sign_history_amplitude_calibration import admission
    reports = [ROOT / 'reports/v2d_sign_development_20261113' / name for name in
               ('history_persona_feasibility.json', 'history_persona_feasibility_with_initial.json')]
    studies = [read(p) for p in reports]
    reference, expanded = studies
    assert reference['existing_gates'] == expanded['existing_gates'] == GATES
    records = {r['sample_id']: r for r in expanded['feature_records']}
    excluded = expanded['query_ids_never_loaded']
    assert set(records).isdisjoint(excluded)
    # Every source capsule is verified before freezing; no query is opened.
    for record in records.values():
        assert sha(record['source_path']) == record['source_sha256']
    rows, aggregate_admission = [], []
    for number, names in FEATURES.items():
        cases = [next(c for c in s['cases'] if c['clip_id'] == number) for s in studies]
        admitted = admission(cases, names, GATES)
        # The already frozen two-feature 214 v1 is diagnostic only. Never drop
        # a conjunct after robot outputs or mistake featurewise gates for the
        # complete rule's coverage. Future eligible candidates must pass both.
        if not admitted['eligible'] and number != 214:
            raise ValueError(f'Complete criterion fails source admission: {number}')
        aggregate_admission.append(dict(clip_id=number, **admitted,
            status='SOURCE_ELIGIBLE_PENDING_NATIVE_CONTROLS' if admitted['eligible'] else 'DIAGNOSTIC_SOURCE_AGGREGATE_GATE_FAILED'))
        case = cases[1]
        base_path, = ROOT.glob(f'configs/tasks/autsl_*_clip{number}.json')
        base = read(base_path)
        constraints = []
        for name in names:
            checks = [next(c for c in row['candidate_features'] if c['feature'] == name) for row in cases]
            assert all(c['meets_historical_feasibility_gates'] for c in checks)
            constraints.append(dict(feature=name, minimum=checks[1]['minimum'], maximum=checks[1]['maximum'],
                units='shoulder widths', source_calibration=[dict(study=str(p.relative_to(ROOT)),
                    support_count=c['support_count'], heldout_same_user_coverage=c['heldout_same_user_coverage'],
                    same_action_wrong_user_rejection=c['same_action_wrong_user_rejection'],
                    wrong_user_comparisons=c['wrong_user_comparisons']) for p, c in zip(reports, checks)]))
        criterion = dict(schema=SCHEMA, clip_id=number, status='FROZEN_SOURCE_CANDIDATE_PENDING_NATIVE_CONTROLS',
            binding=case['binding'], source_condition=base['source_condition'],
            scope='New whole-recording history-amplitude consistency criterion; not transfer of original neutral-normalized rules, identity attribution or an explicit personal preference.',
            source_task_contract=dict(path=str(base_path.relative_to(ROOT)), sha256=sha(base_path)),
            constraints=constraints, aggregation='all_constraints', support_ids=case['support_ids'],
            support_records=[records[sid] for sid in case['support_ids']],
            calibration=dict(gates=GATES, studies=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in reports],
                selection='Amplitude features passing unchanged gates in both inventories; final intervals from the expanded support inventory. All feature failures and folds remain in the studies.',
                training='Whole-gloss leave-out; wrong-user negatives restricted to the held-out gloss.',
                query_ids_never_loaded=excluded, missing_support=expanded['missing_support'],
                comparison_records=[dict(sample_id=r['sample_id'], user_id=r['user_id'], action=r['action'],
                    source_path=r['source_path'], source_sha256=r['source_sha256']) for r in records.values()],
                source_extractor=dict(path='scripts/v2d_source_motion_features.py', sha256=sha(ROOT / 'scripts/v2d_source_motion_features.py')),
                original_validity_gates=dict(path='scripts/v2d_persona_validity.py', sha256=sha(ROOT / 'scripts/v2d_persona_validity.py'))),
            measurement_window=WINDOW,
            morphology_limits=['Source wrists are monocular MHR predictions; robot wrists are measured G1 joint origins, not anatomical equivalence.',
                'Only frontal-plane shoulder-width normalization is used; no neutral trace, morphology gain, offset or trajectory adjustment.',
                'Robot approach and finish motion remain included; source clips are whole recordings with different boundaries.',
                'Fixed pelvis, G1 proportions, mounted hands and mirrored control can constrain achievable amplitudes.',
                'Source processing-cohort sensitivity and limited wrong-user population limit generalization.'],
            original_persona=dict(status='PENDING_SOURCE_PERSONA_ADAPTER', replaced=False,
                evidence=copy.deepcopy(base['source_persona_applicability']['evidence'])),
            native_qualification=dict(status='PENDING', primary_score_enabled=False,
                requires=['Measured native positive with unchanged task PASS and amplitude PASS.',
                          'Measured native no-action rejected (FAIL or insufficient post-initialization measurements).',
                          'Measured native wrong-style with unchanged task PASS and amplitude FAIL.',
                          'Hash-bound source provenance and control evidence frozen before model evaluation.'],
                controls_are_auxiliary=True, threshold_tuning_after_outputs=False))
        criterion_path = ROOT / f'configs/persona/sign_history_amplitude_v1/clip{number}.json'
        freeze(criterion_path, criterion)
        contract = copy.deepcopy(base)
        contract['source_persona_candidate'] = dict(schema=SCHEMA, explicit_opt_in=True,
            criterion_path=str(criterion_path.relative_to(ROOT)), criterion_sha256=sha(criterion_path), criterion=criterion)
        contract_path = ROOT / 'configs/tasks/persona_candidates' / (base_path.stem + '_history_amplitude_v1.json')
        freeze(contract_path, contract)
        rows.append(dict(clip_id=number, contract_path=str(contract_path.relative_to(ROOT)), contract_sha256=sha(contract_path),
            criterion_path=str(criterion_path.relative_to(ROOT)), criterion_sha256=sha(criterion_path), features=list(names)))
    freeze(ROOT / 'reports/v2d_sign_development_20261113/history_amplitude_freeze.json',
           dict(schema=SCHEMA, frozen_before_prospective_controls=True, source_only=True, rows=rows,
                legacy_rules_replaced=0, primary_persona_scores_enabled=0, source_motion_modified=False))
    freeze(ROOT / 'reports/v2d_sign_development_20261113/history_amplitude_source_admission.json',
           dict(schema='sign_history_amplitude_source_admission.v1', rows=aggregate_admission,
                original_frozen_criteria_unchanged=True, primary_persona_scores_enabled=0))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
