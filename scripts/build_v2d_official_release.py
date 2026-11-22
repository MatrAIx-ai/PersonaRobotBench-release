#!/usr/bin/env python3
"""Assemble the fixed 170-source development release from authenticated records.

This command never launches an actor. Valid FAIL episodes remain in the cohort.
It refuses to publish an incomplete ten-case cohort or an unbound persona score.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v2d_official_170_20261114'
BASE = 'reports/v2d_persona20_20261114'
BINDINGS = {
    'early': f'{BASE}/wlasl/early130_runnable_case_recipe01.json',
    'wlasl': f'{BASE}/wlasl/execution_bindings_final10.json',
    'actionsense': f'{BASE}/actionsense/scope10_01/execution_bindings10.json',
    'epic_kitchens': f'{BASE}/epic/scope10_01/execution_bindings10.json',
    'arctic': f'{BASE}/arctic/scope10_final01/execution_bindings10.json',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                sha256=sha(path.read_bytes()))


def load(path):
    path = Path(path)
    return json.loads((path if path.is_absolute() else ROOT/path).read_bytes())


def bound(record):
    path = Path(record['path'])
    path = path if path.is_absolute() else ROOT/path
    raw = path.read_bytes()
    if sha(raw) != record['sha256']:
        raise ValueError(f'Changed bound input: {path}')
    return json.loads(raw)


def validated_selection(plan, catalog, early, newer):
    """Selection is fixed by IDs/executable criteria, never by PASS."""
    expected = plan['historical_target_counts']
    if Counter(r['dataset'] for r in early) != Counter(expected):
        raise ValueError('Historical retained cohort counts changed')
    for dataset, ids in plan['new_scope_ids'].items():
        rows = newer[dataset]
        if len(rows) != 10 or {r['clip_id'] for r in rows} != set(ids):
            raise ValueError(f'{dataset}: expected its ten fixed source IDs')
        if any(r.get('valid_executions') != 1 or type(r.get('persona_constraints_pass')) is not bool
               or type(r.get('task_success')) is not bool for r in rows):
            raise ValueError(f'{dataset}: ten valid, measured evaluations are not complete')
    ids = [r['clip_id'] for r in early] + [r['clip_id'] for rows in newer.values() for r in rows]
    if len(ids) != plan['target_total'] or len(set(ids)) != len(ids):
        raise ValueError('Release source IDs must be unique')
    if any(i not in catalog for i in ids):
        raise ValueError('Foreign source ID')
    return sorted(ids)


def normalize_binding(dataset, binding, document):
    if dataset in ('gait3d', 'autsl', 'ntu120'):
        return dict(public_input=binding['public_input'], private_criterion=binding['private_criterion'],
                    case=binding['case'], producer=dict(path=str(ROOT), commit=None, kind='release_checkout'),
                    mandatory_scene_guard=binding['mandatory_scene_guard'], criteria_mode=binding['criteria_mode'])
    if dataset == 'wlasl':
        producer = document['producer']
        return dict(public_input=binding['profile_handoff'], private_criterion=binding['source_persona_criteria'],
                    case=binding['case_configuration'], producer=producer,
                    mandatory_scene_guard={}, criteria_mode=binding['persona_criterion_scope'])
    if dataset in ('actionsense', 'epic_kitchens'):
        return dict(public_input=binding['bound_parameter_files']['profile_handoff'],
                    private_criterion=binding['private_external_persona_criterion'], case=binding['case'],
                    producer=binding['producer'], mandatory_scene_guard={},
                    criteria_mode='DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY')
    # ARCTIC is routed through its qualified model plan, never through a guessed root case.
    if not binding.get('model_plan') or not binding.get('model_producer'):
        raise ValueError(f"ARCTIC {binding['clip_id']} has no qualified model binding")
    model_plan = bound(binding['model_plan'])
    cases = model_plan.get('cases') or model_plan.get('cases_path')
    if isinstance(cases, dict): cases = cases.get('path')
    case = None
    command = binding.get('actor_batch_command') or []
    if '--cases' in command:
        case_rows = load(command[command.index('--cases')+1])
        case_rows = case_rows.get('cases', []) if isinstance(case_rows, dict) else case_rows
        case = next((r for r in case_rows if r['clip_id'] == binding['clip_id']), None)
    return dict(public_input=binding['profile_handoff'], source_public_input=binding['source_public_context'],
                private_criterion=binding['criterion'],
                case=case, producer=binding['model_producer'], mandatory_scene_guard={},
                criteria_mode='DEVELOPMENT_SOURCE_HISTORY_CONSISTENCY')


def metrics(rows):
    fields = ('task_success_original','task_success','persona_constraints_pass_original',
              'persona_constraints_pass','joint_success_original','joint_success','physical_quality')
    result = {}
    for field in fields:
        values = [r[field] for r in rows if type(r.get(field)) is bool]
        result[field] = dict(passed=sum(values), evaluated=len(values), unknown=len(rows)-len(values),
                             rate_percent=100*sum(values)/len(values) if values else None)
    return result


def build(out, config, report_dir, calibration):
    from v2d_task_precision import load_policy, score_archive
    from rescore_v2d_task import historical, historical_persona

    plan = load('reports/v2d_official_20261114/release_plan.json')
    catalog_rows=load('motion_player/index.json')['samples']
    catalog = {r['number']:r for r in catalog_rows}
    if len(catalog_rows)!=700 or set(catalog)!=set(range(1,701)):
        raise ValueError('Original source catalog must retain all 700 distinct IDs')
    dataset_records={ds:{str(r['sample_id']):r for r in load(f'manifests/{ds}.json')['samples']}
                     for ds in set(r['dataset'] for r in catalog_rows)}
    documents = {k:load(v) for k,v in BINDINGS.items()}
    early = documents['early']['rows']
    status_paths={ds:(f'{BASE}/arctic/scope10_final01/original20_status.json' if ds=='arctic'
                      else f'{BASE}/{"epic" if ds=="epic_kitchens" else ds}/sample_results.json')
                  for ds in plan['new_scope_ids']}
    newer = {ds:load(path)['rows'] for ds,path in status_paths.items()}
    newer = {ds:[r for r in rows if r['clip_id'] in plan['new_scope_ids'][ds]] for ds,rows in newer.items()}
    selected = validated_selection(plan,catalog,early,newer)
    calibration_value = load(calibration)
    if calibration_value['status'] != 'CALIBRATED_DEVELOPMENT_ONLY':
        raise ValueError('The two ten-case offline calibration groups must be complete')
    # Calibration output exposes source-score/run hashes and all original outcomes.
    calibration_rows = [r for group in calibration_value['datasets'].values() for r in group['rows']]
    calibrated = {(r['dataset'],r['clip_id']):r for r in calibration_rows}
    policy, policy_hash, helper = load_policy()
    historical_rows = historical(policy,helper)
    historical_persona(historical_rows)
    old = {(r['clip_id'],r['source_run_sha256']):r for r in historical_rows}
    binding_rows = {r['clip_id']:(r, documents['early'], 'early') for r in early}
    for ds in newer:
        for r in documents[ds]['rows']: binding_rows[r['clip_id']] = (r,documents[ds],ds)
    actuals = {r['clip_id']:r for rows in newer.values() for r in rows}
    rows = []
    for clip in selected:
        source = catalog[clip]; ds = source['dataset']; binding, document, key = binding_rows[clip]
        normalized = normalize_binding(ds,binding,document)
        profile = bound(normalized['public_input']); bound(normalized['private_criterion'])
        source_binding = profile.get('binding', binding.get('source_binding'))
        if not source_binding or str(source_binding['user_id']) != str(source['user_id']) or str(source_binding['query_id']) != str(source['sample_id']) or source_binding['source_dataset'] != ds:
            raise ValueError(f'Source/profile mismatch: {clip}')
        record=dataset_records[ds][str(source['sample_id'])]
        record_sha=sha(json.dumps(record,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
        if source_binding.get('source_record_sha256')!=record_sha:
            raise ValueError(f'Source profile no longer binds the released record: {clip}')
        if key == 'early':
            run_ref = binding['source_run']; bound(run_ref)
            measured = dict(old[(clip,run_ref['sha256'])])
            persona_ref = binding['offline_persona_scoring']['saved_score_summary']
            reference = dict(source_run=run_ref, persona_score=persona_ref,
                             historical_conditioning_limitations=binding['limitations'],
                             new_public_profile_was_used=binding['new_profile_used_for_historical_action'])
        else:
            actual = actuals[clip]
            score_path = actual.get('persona_score_path') or actual['result_path']
            value = load(score_path); score_ref = ref(score_path)
            run_ref = value.get('source_run') or value.get('run')
            if isinstance(run_ref,str):run_ref=dict(path=run_ref,sha256=value['source_run_sha256'])
            if run_ref:bound(run_ref)
            measured = dict(clip_id=clip,dataset=ds,task_success_original=actual['task_success'],
                            task_success=actual['task_success'],task_success_precision=None,
                            source_run_sha256=run_ref['sha256'] if run_ref else None,
                            physical_quality=actual['physical_quality'],persona_constraints_pass=actual['persona_constraints_pass'])
            # Only WLASL and EPIC in this cohort have task precision adapters.
            if ds in ('wlasl','epic_kitchens'):
                if ds=='wlasl':
                    archive = Path(score_path).parents[1]/'native_archive'
                    if not (archive/'manifest.json').exists():
                        archive_value=value.get('archive') or value.get('native_archive')
                        archive=Path(archive_value['path'] if isinstance(archive_value,dict) else archive_value)
                else:
                    ar=value['archive_manifest'];archive=Path(ar['path'] if isinstance(ar,dict) else ar).parent
                precise=score_archive(archive,policy,helper,[score_path])
                if precise['source_run_sha256']!=measured['source_run_sha256'] or type(precise['task_success']) is not bool:
                    raise ValueError(f'Precision archive does not close {clip}')
                measured.update(precise)
            reference=dict(source_run=run_ref,persona_score=score_ref,new_public_profile_was_used=True)
            if run_ref is None:
                if ds!='arctic' or value.get('schema')!='arctic.persona20.recovered_actual_score/1':
                    raise ValueError(f'Missing authenticated run: {clip}')
                reference['recovered_original_execution']=True
        original_persona=measured['persona_constraints_pass']
        measured['valid_executions']=1
        row=dict(clip_id=clip,dataset=ds,user_id=str(source['user_id']),sample_id=source['sample_id'],
                 source_binding=source_binding,**normalized,
                 execution_binding=binding,execution_binding_source=ref(ROOT/BINDINGS[key]),
                 reference=reference,metrics=measured)
        row['metrics']['persona_constraints_pass_original']=original_persona
        if ds in ('actionsense','arctic'):
            from calibrate_v2d_persona_release import apply_to_new_score
            changed=calibrated[(ds,clip)]
            if changed['source_score_sha256']!=reference['persona_score']['sha256']:
                raise ValueError(f'Calibration used a different episode/score: {clip}')
            fixed_path=Path(calibration).parent/ds/'criterion.json'
            checked=apply_to_new_score(ds,bound(reference['persona_score']),bound(row['private_criterion']),load(fixed_path))
            if changed['persona_constraints_pass_original'] is not original_persona or checked['persona_constraints_pass_calibrated'] is not changed['persona_constraints_pass_calibrated']:
                raise ValueError(f'Frozen persona calibration does not reproduce: {clip}')
            row['metrics']['persona_constraints_pass']=changed['persona_constraints_pass_calibrated']
            row['persona_calibration']=dict(release=ref(fixed_path),
                                            calibration_summary=ref(calibration),row=changed)
        m=row['metrics'];m['joint_success_original']=m['task_success_original'] and original_persona
        m['joint_success']=m['task_success'] and m['persona_constraints_pass']
        rows.append(row)
    counts=dict(Counter(r['dataset'] for r in rows))
    release=dict(schema='v2d.official_release/1',version=VERSION,status='RELEASED_DEVELOPMENT_COHORT',
                 source_catalog_count=700,sample_count=len(rows),clip_ids=selected,dataset_counts=counts,
                 task_policy=policy['version'],task_policy_sha256=policy_hash,
                 persona_calibration=ref(calibration),selection_basis=plan['retention_basis'],
                 code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                 rows=rows,model_success_is_not_scene_readiness=True,
                 measured_status_inputs={ds:ref(ROOT/path) for ds,path in status_paths.items()},
                 other_persona_criteria_unchanged=True,
                 scope='Saved-action development evaluation and versioned future execution bindings; not a held-out test.',
                 original_catalog_and_results_modified=False)
    summary=dict(version=VERSION,total_samples=len(rows),dataset_counts=counts,metrics=metrics([r['metrics'] for r in rows]),
                 by_dataset={ds:metrics([r['metrics'] for r in rows if r['dataset']==ds]) for ds in counts},
                 new_model_calls=0,new_simulations=0,task_version=policy['version'],
                 persona_calibration=ref(calibration),cohort_selection_by_success=False)
    for path,value in [(out,release),(config,dict(schema='v2d.official_dispatch/1',version=VERSION,
                      manifest=str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
                      manifest_sha256=sha((json.dumps(release,indent=2,allow_nan=False)+'\n').encode()),
                      default_backend='codex',default_model='gpt-6-astra',reasoning_effort='medium'))]:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    report_dir.mkdir(parents=True,exist_ok=False)
    (report_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    fields=['clip_id','dataset','user_id','task_success_original','task_success','persona_constraints_pass_original','persona_constraints_pass','joint_success','physical_quality']
    with (report_dir/'sample_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        w.writerows(dict(r['metrics'],clip_id=r['clip_id'],dataset=r['dataset'],user_id=r['user_id']) for r in rows)
    lines=['# Official V2D development cohort','',
           f"Release `{VERSION}`: {len(rows)} selected sources; the original 700-source catalog is preserved.",'',
           '| Dataset | Sources | Original Task | Official Task | Original Persona | Release Persona | Joint Task + Persona | Physical |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds,group in summary['by_dataset'].items():
        cells=[]
        for field in ('task_success_original','task_success','persona_constraints_pass_original','persona_constraints_pass','joint_success','physical_quality'):
            m=group[field];cells.append(f"{m['passed']}/{m['evaluated']} ({m['rate_percent']:.1f}%)" if m['evaluated'] else 'N/A')
        lines.append('| '+ds+' | '+str(counts[ds])+' | '+' | '.join(cells)+' |')
    lines+=['',
            'Task and standalone Persona have separate measured denominators. Joint success requires both. A model failure is retained; it does not establish a broken environment. Qualification and physical quality are separate evidence.',
            '',
            'Task precision16 and ActionSense/ARCTIC persona calibration were selected after observing development episodes. Original scores are retained. These rates are not held-out model-performance estimates; future runs apply the frozen versions without searching for a target rate. Other persona criteria are unchanged.',
            '',
            'Native termination uses the original task contracts. Gait retains its historical numerical actor-profile projection; the newer descriptive profile is not claimed to have generated its old actions.',
            '',
            '[Per-source results](sample_results.csv) · [Exact denominators](summary.json)',
            '']
    (report_dir/'README.md').write_text('\n'.join(lines))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'manifests/v2d_release/official_v2d_20261114.json')
    p.add_argument('--config',type=Path,default=ROOT/'configs/persona_run/v2d_official.json')
    p.add_argument('--report-dir',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.out.resolve(),a.config.resolve(),a.report_dir.resolve(),a.calibration.resolve()),indent=2))


if __name__=='__main__':main()
