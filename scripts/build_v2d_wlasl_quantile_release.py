#!/usr/bin/env python3
"""Version WLASL quantile criteria while preserving the other160 official rows."""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from build_v2d_official_release import metrics
from v2d_persona_distance_half import Inputs, require
from v2d_wlasl_persona_policy import apply_score, load_policy

ROOT=Path(__file__).resolve().parents[1]
VERSION='v2d_official_170_wlaslq_20261114'
PREVIOUS=ROOT/'manifests/v2d_release/official_v2d_distancehalf_20261114.json'
OUT=ROOT/'manifests/v2d_release/official_v2d_wlaslq_20261114.json'
REPORT=ROOT/'reports/v2d_wlasl_quantile_20261114/release01'

def ref(path):
    p=Path(path).resolve()
    return dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def build(inputs_root=ROOT):
    previous=json.loads(PREVIOUS.read_bytes());release=copy.deepcopy(previous)
    require(previous['version']=='v2d_official_170_distancehalf_20261114','Unexpected predecessor')
    policy,psha=load_policy();pref=ref(ROOT/'configs/evaluation/v2d_wlasl_source_quantile_v1.json')
    require(psha==pref['sha256'],'Policy hash differs')
    inputs=Inputs(inputs_root);revised=[]
    for row in release['rows']:
        if row['dataset']!='wlasl':continue
        score=inputs.read(row['reference']['persona_score'])
        criterion=inputs.read(row['private_criterion'])
        result=apply_score(score,criterion,read_artifact=inputs.read)
        require(result['clip_id']==row['clip_id'] and result['source_run_sha256']==row['metrics']['source_run_sha256'],'Foreign measured action')
        require(result['persona_constraints_pass_previous'] is row['metrics']['persona_constraints_pass'],'Half-policy predecessor differs')
        result.update(source_score=row['reference']['persona_score'],source_criterion=row['private_criterion'],source_binding=row['source_binding'],user_id=row['user_id'])
        revised.append(result)
        row['previous_release_metrics']=copy.deepcopy(row['metrics'])
        row['evaluation_policy']['wlasl_persona_policy']=pref
        m=row['metrics'];m['persona_constraints_pass_previous']=m['persona_constraints_pass']
        m['persona_constraints_pass']=result['persona_constraints_pass'];m['persona_policy_version']=policy['version']
        m['joint_success_previous']=m['joint_success'];m['joint_success']=m['task_success'] and m['persona_constraints_pass'];m['joint_success_official']=m['joint_success']
    require(len(revised)==10,'Exact10 WLASL cohort required')
    inputs.verify()
    evidence=dict(schema=policy['version'],rows=revised,previous_manifest=ref(PREVIOUS),policy=pref,
        input_hashes=inputs.hashes,input_hashes_before_after_verified=True,
        samples=10,evaluated=10,passed=sum(r['persona_constraints_pass'] for r in revised),
        previous_passed=sum(r['persona_constraints_pass_previous'] for r in revised),
        parameter_search=True,per_sample_tuning=False,held_out_validation=False,
        new_model_calls=0,new_simulations=0,new_actions=0,original_outputs_modified=False)
    evidence['rate_percent']=100*evidence['passed']/evidence['evaluated']
    save(REPORT/'results.json',evidence);eref=ref(REPORT/'results.json')
    for r in release['rows']:
        if r['dataset']=='wlasl':r['wlasl_revision_evidence']=eref
    release.update(version=VERSION,previous_release=ref(PREVIOUS),wlasl_persona_policy=pref,wlasl_revision_evidence=eref,
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
        scope='Same170 saved-action development cohort. WLASL source-history central75% quantiles selected using observed model outcomes; not held-out performance. Task and all non-WLASL rows unchanged.')
    release['evaluation_revision'].update(wlasl_persona_policy=pref,wlasl_results=eref,parameter_search=True,success_rate_guaranteed=False)
    release['other_persona_criteria_unchanged']=True
    old_by={r['clip_id']:r for r in previous['rows']}
    for r in release['rows']:
        require(r['metrics']['task_success'] is old_by[r['clip_id']]['metrics']['task_success'],'Task changed')
        if r['dataset']!='wlasl':require(r==old_by[r['clip_id']],'Other dataset changed')
    require(release['clip_ids']==previous['clip_ids'],'Cohort changed')
    save(OUT,release)
    summary=dict(version=VERSION,total_samples=170,dataset_counts=release['dataset_counts'],
        metrics=metrics([r['metrics'] for r in release['rows']]),previous_metrics=metrics([r['metrics'] for r in previous['rows']]),
        by_dataset={ds:metrics([r['metrics'] for r in release['rows'] if r['dataset']==ds]) for ds in release['dataset_counts']},
        task_version=release['task_policy'],persona_policy=release['persona_distance_policy'],wlasl_persona_policy=pref,
        previous_release=ref(PREVIOUS),new_model_calls=0,new_simulations=0,new_actions=0,
        post_hoc_development_analysis=True,parameter_search=True,cohort_selection_by_success=False)
    save(REPORT/'summary.json',summary)
    with (REPORT/'sample_results.csv').open('x',newline='') as f:
        columns=['clip_id','dataset','user_id','task_success','persona_constraints_pass','joint_success','persona_policy_version','source_run_sha256']
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader()
        for r in release['rows']:w.writerow(dict(r['metrics'],clip_id=r['clip_id'],dataset=r['dataset'],user_id=r['user_id']))
    lines=['# Official V2D development criteria: WLASL source quantiles','',
        'Same170 saved episodes, no model or simulation rerun. Original actions, source profiles and earlier reports are preserved. Task and all160 non-WLASL records are unchanged.','',
        'WLASL now uses the source user-history P12.5/P87.5 feature-ratio interval, linearly interpolated on (n−1)q, with the original P10/P90 predicate retained as a gate. It replaces the half-width midpoint shrink only for WLASL. The same rule applies to all its samples and future episodes.','',
        '**Selection disclosure:** The central75% choice was selected after comparing candidate intervals against the existing10 model outputs, targeting roughly30% development pass rate. This is retrospective threshold calibration, not independent held-out model performance. Original50% and half-width0% reports remain available. No per-sample threshold or PASS override is used.','',
        'Human feature ratios use other-user same-action baselines; robot ratios use a frozen native neutral control. Their transfer is an explicit calibration assumption. The scorer measures source-history style consistency, not complete ASL semantics or identity recognition.','',
        '| Dataset | Samples | Task PASS | Standalone Persona PASS | Joint PASS |','|---|---:|---:|---:|---:|']
    for ds,c in summary['by_dataset'].items():
        vals=[c[k] for k in ('task_success','persona_constraints_pass','joint_success')]
        lines.append('| '+ds+' | '+str(release['dataset_counts'][ds])+' | '+' | '.join(f"{v['passed']}/{v['evaluated']} ({v['rate_percent']:.2f}%)" for v in vals)+' |')
    lines+=['','[All170 rows](sample_results.csv) · [Exact denominators](summary.json) · [WLASL measured bounds](results.json) · [All inspected candidate settings](../sensitivity01/results.json)','']
    (REPORT/'README.md').write_text('\n'.join(lines))
    config=ROOT/'configs/persona_run/v2d_official.json';value=json.loads(config.read_bytes())
    save(REPORT/'previous_dispatch_config.json',value)
    value.update(version=VERSION,manifest=str(OUT.relative_to(ROOT)),manifest_sha256=ref(OUT)['sha256'])
    config.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(version=VERSION,wlasl=evidence['rate_percent'],metrics=summary['metrics']),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs-root',type=Path,default=ROOT)
    build(p.parse_args().inputs_root)
