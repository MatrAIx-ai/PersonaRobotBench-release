"""Bind design/calibration-exposed sign sources for explicit development use.

No query media is read and no motion is changed. All task fields are inherited
from the exact same-language/gloss/variation template. These contracts live in a
subdirectory outside automatic evaluation registration; --contract selects one
explicitly. Their exposure is disclosed, never called independent holdout data.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import bind_sign_source_contracts as base

ROOT = base.ROOT
GENERATOR = 'scripts/bind_sign_development_contracts.py'
REPORT_DIR = Path('reports/v2d_sign_development_20261113')
ELIGIBLE_REASONS = {'CALIBRATION_OR_TASK_DESIGN_EXPOSED_QUERY', 'CALIBRATION_SAME_QUERY_OR_USER'}
WLASL_TEMPLATES = {
    ('computer', 0): 'wlasl_computer_forearm_humanoid_v1.json',
    ('computer', 1): 'wlasl_computer_humanoid_v3.json',
    ('before', 1): 'wlasl_before2_humanoid_v1.json',
    ('thin', 1): 'wlasl_thin_humanoid_v1.json',
    ('hot', 0): 'wlasl_hot_humanoid_v1.json',
    ('many', 0): 'wlasl_many_humanoid_v1.json',
    ('mother', 0): 'wlasl_mother_humanoid_v1.json',
    ('what', 0): 'wlasl_what2_humanoid_v1.json',
    ('bed', 0): 'wlasl_bed_humanoid_v1.json',
    ('bowling', 0): 'wlasl_bowling_humanoid_v1.json',
    ('family', 0): 'wlasl_family_humanoid_v1.json',
    ('graduate', 0): 'wlasl_graduate_humanoid_v2.json',
}


def derive(decision, manifests, entries, retained, root=ROOT):
    root = Path(root)
    condition, number = decision['source_condition'], decision['clip_id']
    key = base.family_key(condition)
    relative = base.TEMPLATES.get(key)
    if relative is None:
        relative = 'configs/tasks/' + WLASL_TEMPLATES[key[1:]]
    template = base.read(root / relative)
    if relative not in decision['template_candidates'] or base.family_key(template['source_condition']) != key:
        raise ValueError('Development source needs an existing same-language/gloss/variation template')
    original_report = root / template['calibration']['report']
    historical = base.read(original_report)
    if (historical['contract_sha256'] != base.sha(root / relative)
            or any(str(v).startswith(('NOT_MET', 'NOT_VERIFIABLE')) for v in historical['criteria_status'].values())):
        raise ValueError('Template lacks its original intact calibration evidence')
    source = next(s for s in manifests[condition['dataset']] if str(s['sample_id']) == condition['sample_id'])
    authority = retained[number]
    legacy = root / f'reports/v2d_tasks/interface_snapshots/20261106/clip_{number}/criteria.json'
    extra = []
    if authority['source_persona_criteria'] or legacy.is_file():
        applicability = base.persona_applicability(root, entries[number], source, authority)
    else:
        if authority['evaluation_track'] != 'TASK_ONLY' or authority['source_persona_scoring_state'] != 'N/A':
            raise ValueError('Missing persona evidence cannot be inferred to be N/A')
        # This is a NEW record of the authoritative absence, not a fabricated old snapshot.
        evidence_path = REPORT_DIR / f'persona_absence_clip{number}.json'
        absence = dict(schema='development_persona_absence.v1', status='NOT_EVALUATED', constraints=[],
            binding=dict(source_dataset=condition['dataset'], query_id=condition['sample_id'],
                         user_id=condition['user_id'], source_record_sha256=base.registry.json_hash(source)),
            reason='Authoritative criterion-retention record has TASK_ONLY and no source-persona criterion; no legacy snapshot is present.',
            authority=dict(path=str(base.RETENTION), sha256=base.sha(root/base.RETENTION),
                           row_sha256=base.registry.json_hash(authority), clip_id=number),
            historical_measurement_claim=False)
        absence_body = base.encoded(absence)
        extra.append((evidence_path, absence_body))
        applicability = dict(status='N/A', evaluation_track=authority['evaluation_track'],
            retained_for_evaluation=authority['retained_for_evaluation'], retained_source_persona_criteria=[],
            evidence=[dict(path=str(evidence_path), sha256=hashlib.sha256(absence_body).hexdigest(),
                           status='NOT_EVALUATED', constraint_count=0, reason=absence['reason'])],
            current_native_sign_persona_scorer_available=False, frozen_criterion_dropped=False,
            scope='No retained source-persona criterion; new authoritative-absence record, not historical calibration.')
    contract = copy.deepcopy(template)
    contract['source_condition'] = condition
    contract['user_history'] = base.support_history(manifests[condition['dataset']], condition)
    contract['source_persona_applicability'] = applicability
    contract['source_persona_evaluation'] = 'PENDING_SOURCE_PERSONA_ADAPTER' if applicability['status']=='FROZEN_PENDING_ADAPTER' else 'N/A'
    if applicability['status']=='FROZEN_PENDING_ADAPTER':
        contract['source_persona_status'] = 'The exact-source frozen persona criteria are retained with their original hashes. Native geometry/ready-state transfer is unproven; persona remains pending and is not scored by this development task.'
    exposure = dict(scope='DEVELOPMENT_ONLY', independent_holdout=False,
        reason=decision['reason'], query_in_declared_design_exposure=number in base.DESIGN_EXPOSURE.get(key[:2], ()),
        calibration_same_query=template['calibration']['sample_id']==condition['sample_id'],
        calibration_same_user=str(template['calibration']['signer_id'])==condition['user_id'],
        design_exposure_clip_ids=list(base.DESIGN_EXPOSURE.get(key[:2], ())),
        new_query_media_inspected=False,
        statement='Explicit development/control source binding; existing task-design/calibration exposure is allowed and disclosed. Results must not be presented as independent held-out evaluation.')
    contract['evaluation_scope'] = exposure
    contract['source_binding_derivation'] = dict(generator=GENERATOR,
        kind='development_exact_source_binding_of_unchanged_native_component_contract',
        template_contract=relative, template_contract_sha256=base.sha(root/relative),
        historical_calibration_report=str(original_report.relative_to(root)),
        historical_calibration_report_sha256=base.sha(original_report),
        note='No new calibration/control/model run. All task fields and raw motion remain unchanged. Development exposure is explicit; persona applicability is separate.')
    report_path = REPORT_DIR / f'sign_development_clip{number}.json'
    contract['calibration']['report'] = str(report_path)
    for field in base.IMMUTABLE_FIELDS:
        if contract.get(field) != template.get(field):
            raise ValueError('Development binding changed frozen task field: '+field)
    path = Path('configs/tasks/development') / f"{template['version']}_clip{number}.json"
    body = base.encoded(contract, indent=1)
    report = dict(schema='sign_development_binding.v1', status='SOURCE_BOUND_NOT_EXECUTED',
        clip_id=number, source_condition=condition, source_record_sha256=base.registry.json_hash(source),
        contract_path=str(path), contract_version=contract['version'], contract_sha256=hashlib.sha256(body).hexdigest(),
        query_sample_id=condition['sample_id'], heldout_query_read=False,
        heldout_query_read_scope='No new media inspected in this binding operation; no historical holdout claim.',
        evaluation_scope=exposure, template_contract=relative, template_contract_sha256=base.sha(root/relative),
        calibration_evidence=dict(path=str(original_report.relative_to(root)), sha256=base.sha(original_report),
            query_sample_id=historical['query_sample_id'], contract_sha256=historical['contract_sha256'],
            reuse_basis='Unchanged task criteria/geometry only; original calibration source may be this query/user.'),
        calibration_sample=historical['calibration_sample'], criteria_status=historical['criteria_status'],
        criteria_sha256=base.registry.json_hash(contract['criteria']),
        source_persona_applicability=applicability, support_count=len(contract['user_history']),
        new_model_calls=0, new_simulations=0, new_calibration_runs=0, new_control_runs=0, source_motion_modified=False)
    return path, body, report_path, base.encoded(report), extra


def build(root=ROOT, *, write=False):
    root = Path(root)
    decisions, manifests = base.audit(root)
    entries = {e['number']:e for e in base.read(root/'motion_player/index.json')['samples']}
    retained = {r['clip_id']:r for r in base.read(root/base.RETENTION)['samples']}
    rows, artifacts = [], []
    for decision in decisions:
        if decision['reason'] not in ELIGIBLE_REASONS:
            continue
        path, body, report, report_body, extra = derive(decision, manifests, entries, retained, root)
        for relative, payload in [*extra, (path,body), (report,report_body)]:
            base.unchanged_or_absent(root/relative,payload)
            artifacts.append((relative,payload))
        contract = json.loads(body)
        rows.append(dict(clip_id=decision['clip_id'], source_condition=decision['source_condition'],
            contract=str(path), evidence=str(report), evaluation_scope=contract['evaluation_scope'],
            source_persona_state=contract['source_persona_evaluation'], status='SOURCE_BOUND_REQUIRES_PREFLIGHT'))
    summary=dict(schema='sign_development_expansion.v1', generator=GENERATOR,
        scope='Explicit development/control contracts; no independent holdout claim and no new execution.',
        contract_count=len(rows), by_dataset=dict(Counter(r['source_condition']['dataset'] for r in rows)),
        persona_state_counts=dict(Counter(r['source_persona_state'] for r in rows)),
        clip_ids=[r['clip_id'] for r in rows], automatic_evaluation_registration=False,
        new_model_calls=0,new_simulations=0,source_motion_modified=False,contracts=rows)
    artifacts.append((REPORT_DIR/'sign_development_decisions.json',base.encoded(summary)))
    for relative,payload in artifacts:
        base.unchanged_or_absent(root/relative,payload)
    if write:
        for relative,payload in artifacts:
            path=root/relative
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as stream:stream.write(payload)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    result=build(write=args.write)
    print(json.dumps({k:v for k,v in result.items() if k!='contracts'},indent=2))
