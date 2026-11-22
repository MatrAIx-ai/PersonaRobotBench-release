#!/usr/bin/env python3
"""Exploratory uniform tolerance-halving curve on an unchanged saved cohort.

This is a disclosed outcome-targeted diagnostic, NOT a selection of a validated
benchmark standard. Every grid level is reported; original metrics stay intact.
No API, simulation, action replay or per-source threshold tuning occurs.
"""
from __future__ import annotations
import argparse
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import audit_saved_task_thresholds as audit

BASE = ROOT/'reports/v2d_criteria_prompt_completion_20261114/task_sensitivity/run02/summary.json'
MAX_HALVINGS = 12
FACTORS = [2.0**-k for k in range(MAX_HALVINGS+1)]
ADAPTERS = dict(free_walk=audit.free_walk, fixed_step=audit.fixed_step, drawer=audit.drawer, sign=audit.sign)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CachedInputs(audit.Inputs):
    """Read each exact pinned input once per episode, then rehash after the grid."""
    def __init__(self, historical):
        super().__init__(historical)
        self.raw_cache = {}
        self.json_cache = {}

    def raw(self, path, expected=None, historical=False):
        key=str(Path(path).resolve())
        if key not in self.raw_cache:
            self.raw_cache[key]=super().raw(path, expected, historical)
        else:
            wanted=expected or self.historical.get(key)
            if historical and wanted is None:
                raise ValueError('Historical hash is required')
            if wanted is not None and self.hashes[key] != wanted:
                raise ValueError('Conflicting expected input hashes')
        return self.raw_cache[key]

    def read(self, path, expected=None, historical=False):
        key=str(Path(path).resolve())
        data=self.raw(path, expected, historical)
        if key not in self.json_cache:
            self.json_cache[key]=json.loads(data)
        return copy.deepcopy(self.json_cache[key])


def summarize(rows, factors):
    curve=[]
    ids={r['clip_id'] for r in rows}
    if len(rows)!=len(ids)*len(factors):
        raise ValueError('Each episode must appear at every grid level')
    for factor in factors:
        subset=[r for r in rows if r['factor']==factor]
        if len(subset)!=len(ids) or {r['clip_id'] for r in subset}!=ids:
            raise ValueError('Cohort cannot change across factors')
        passed=sum(r['task_success'] for r in subset)
        by_dataset=[]
        for dataset in sorted({r['dataset'] for r in subset}):
            group=[r for r in subset if r['dataset']==dataset]
            count=sum(r['task_success'] for r in group)
            by_dataset.append(dict(dataset=dataset,passed=count,evaluated=len(group),rate_percent=100*count/len(group)))
        curve.append(dict(halvings=subset[0]['halvings'],factor=factor,passed=passed,
                          evaluated=len(subset),rate_percent=100*passed/len(subset),by_dataset=by_dataset))
    return curve


def target_summary(curve):
    return dict(requested_rate_percent=40,approximate_band_percent=[38,42],
                first_within_band=next((r for r in curve if 38<=r['rate_percent']<=42),None),
                first_at_or_below_40=next((r for r in curve if r['rate_percent']<=40),None),
                selected_as_benchmark_standard=False)


def write(path, value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def run(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    baseline=json.loads(BASE.read_text()); base_hash=sha(BASE)
    helper=Path(audit.__file__)
    if sha(helper)!=baseline['script_sha256']:
        raise ValueError('Pinned original half-distance implementation changed')
    eligible=[r for r in baseline['rows'] if r['status']=='EVALUATED']
    if len(eligible)!=202 or sum(r['task_success_original'] for r in eligible)!=195:
        raise ValueError('Expected the fixed 202-case sensitivity cohort')
    declaration=dict(schema='v2d.exploratory_halving_grid.v1',factors=FACTORS,max_halvings=MAX_HALVINGS,
        target_rate_requested_percent=40,approximate_band_percent=[38,42],
        selection_intent='User-requested outcome-targeted sensitivity diagnosis; not confirmatory threshold selection',
        scope='EXPLORATORY_ONLY_NOT_A_VALIDATED_BENCHMARK_STANDARD',all_levels_reported=True,
        common_factor_for_every_source=True,original_primary_metrics_unchanged=True,
        same_cohort_ids=sorted(r['clip_id'] for r in eligible),unscored_other_valid_executions=201,
        excluded_are_not_failures=True,criterion_parameters=audit.POLICY['rules'],
        unchanged=audit.POLICY['exclusions'],reference_controls_requalified=False,
        physical_precision_validated=False,api_calls=0,simulations=0,replays=0,
        baseline_path=str(BASE),baseline_sha256=base_hash,helper_sha256=sha(helper))
    write(output/'declaration.json',declaration)
    rows=[];closure={};increases=[]
    for index,old in enumerate(eligible,1):
        inputs=CachedInputs(old['input_sha256'])
        run_record=inputs.read(old['source_run'],old['source_run_sha256'])
        if run_record['clip_id']!=old['clip_id']:
            raise ValueError('Foreign source run')
        previous=None
        for k,factor in enumerate(FACTORS):
            audit.FACTOR=factor
            detail=ADAPTERS[old['adapter']](run_record,inputs)
            passed=audit.strict_joint(old['task_success_original'],detail['modified_checker_success'])
            if k==0 and passed!=old['task_success_original']:
                raise ValueError('Original factor failed score parity')
            if k==1 and (passed!=old['strict_task_success'] or detail['modified_checks']!=old['modified_checks']):
                raise ValueError('Half-distance level differs from saved canonical audit')
            if previous is False and passed:
                increases.append(dict(clip_id=old['clip_id'],halvings=k,factor=factor))
            previous=passed
            rows.append(dict(clip_id=old['clip_id'],dataset=old['dataset'],adapter=old['adapter'],
                halvings=k,factor=factor,task_success=passed,original_task_success=old['task_success_original'],
                source_run_sha256=old['source_run_sha256'],thresholds=detail['thresholds'],
                modified_checks=detail['modified_checks']))
        inputs.verify()
        for path,digest in inputs.hashes.items():
            if path in closure and closure[path]!=digest:
                raise ValueError('Input changed across episodes')
            closure[path]=digest
        if index%25==0:print(f'{index}/{len(eligible)} episodes, all13 levels',flush=True)
    if sha(BASE)!=base_hash or sha(helper)!=baseline['script_sha256']:
        raise ValueError('Protocol source changed during scan')
    curve=summarize(rows,FACTORS)
    result=dict(schema='v2d.exploratory_halving_result.v1',curve=curve,target_diagnosis=target_summary(curve),
        nonmonotonic_episode_transitions=increases,original_all_valid_task_pass=376,original_all_valid_executions=403,
        unchanged_persona_metrics=True,api_calls=0,simulations=0,replays=0,new_trials=0,
        original_reports_changed=False,scope=declaration['scope'],declaration_sha256=sha(output/'declaration.json'))
    write(output/'summary.json',result);write(output/'sample_scores.json',rows);write(output/'input_hashes.json',closure)
    with (output/'curve.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=['halvings','factor','passed','evaluated','rate_percent'],extrasaction='ignore',lineterminator='\n')
        w.writeheader();w.writerows(curve)
    with (output/'sample_scores.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=['clip_id','dataset','adapter','halvings','factor','task_success','original_task_success','source_run_sha256'],extrasaction='ignore',lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
