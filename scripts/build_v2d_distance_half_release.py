#!/usr/bin/env python3
"""Publish a one-time tolerance revision over the same authenticated episodes.

No actor, simulator, trajectory edit or success-based sample selection occurs.
Original release bytes remain available; the official dispatch pointer advances.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from build_v2d_official_release import metrics

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v2d_official_170_distancehalf_20261114'
OLD = ROOT/'manifests/v2d_release/official_v2d_20261114.json'
NEW = ROOT/'manifests/v2d_release/official_v2d_distancehalf_20261114.json'
REPORT = ROOT/'reports/v2d_distance_half_20261114/release01'


def read(path):
    return json.loads(Path(path).read_bytes())


def ref(path):
    p = Path(path).resolve()
    return dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False)+'\n').encode()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(encoded(value))


def assemble(old, task_rows, persona, task_ref, persona_ref, old_ref):
    from v2d_task_precision import load_policy
    from v2d_persona_distance_half import load_policy as persona_policy
    versions={r['task_version'] for r in task_rows}
    if len(versions)!=1:
        raise ValueError('Task report mixes criterion versions')
    task_policy, task_hash, _ = load_policy(versions.pop())
    pp, pp_hash = persona_policy()
    assert pp['previous_manifest_sha256'] == old_ref['sha256']
    assert persona['previous_manifest']['sha256'] == old_ref['sha256']
    t = {r['clip_id']:r for r in task_rows}
    p = {r['clip_id']:r for r in persona['rows']}
    ids = set(old['clip_ids'])
    if len(t)!=170 or len(p)!=170 or len(task_rows)!=170 or len(persona['rows'])!=170 or set(t)!=ids or set(p)!=ids:
        raise ValueError('Revision must retain the exact170 unique source IDs')
    release = copy.deepcopy(old)
    policy = dict(task_version=task_policy['version'],
        task_policy=dict(path='configs/evaluation/'+task_policy['version']+'.json',sha256=task_hash),
        persona_distance_policy=dict(path='configs/evaluation/v2d_persona_distance_half_v1.json',sha256=pp_hash))
    for row in release['rows']:
        clip=row['clip_id'];a=t[clip];b=p[clip];m=row['metrics'];before=copy.deepcopy(m)
        if a['dataset']!=row['dataset'] or b['dataset']!=row['dataset'] or b['source_binding']!=row['source_binding']:
            raise ValueError('Source identity changed')
        if a['source_run_sha256']!=m['source_run_sha256'] or b['source_run_sha256']!=m['source_run_sha256']:
            raise ValueError('Revision refers to another episode')
        if a['task_success_previous'] is not m['task_success'] or b['persona_constraints_pass_previous'] is not m['persona_constraints_pass']:
            raise ValueError('Previous release score did not reproduce')
        if a['task_version']!=policy['task_version'] or b['persona_policy_version']!=pp['version']:
            raise ValueError('Wrong criterion version')
        if not all(type(x) is bool for x in (a['task_success'],b['persona_constraints_pass'])):
            raise ValueError('Missing evidence cannot be published as a measured outcome')
        if a['task_success']>m['task_success'] or b['persona_constraints_pass']>m['persona_constraints_pass']:
            raise ValueError('A stricter tolerance cannot upgrade a failure')
        row['previous_release_metrics']=before
        row['evaluation_policy']=copy.deepcopy(policy)
        row['distance_revision_evidence']=dict(task=task_ref,persona=persona_ref)
        # Retain original native scores, raw actions, physical results and source binding.
        m.update(task_success=a['task_success'],task_success_precision=a.get('task_success_precision'),
            task_version=policy['task_version'],task_success_previous=before['task_success'],
            precision_checks=a.get('precision_checks'),precision_input_sha256=a.get('precision_input_sha256'),
            persona_constraints_pass=b['persona_constraints_pass'],
            persona_constraints_pass_previous=before['persona_constraints_pass'],
            persona_policy_version=pp['version'],
            joint_success=a['task_success'] and b['persona_constraints_pass'])
        m['joint_success_official']=m['joint_success']
        m['joint_success_previous']=before['joint_success']
    release.update(version=VERSION,previous_release=old_ref,task_policy=policy['task_version'],
        task_policy_sha256=task_hash,persona_distance_policy=policy['persona_distance_policy'],
        evaluation_revision=dict(task_distance_multiplier=task_policy['distance_multiplier'],
            task_relative_to_previous_multiplier=task_policy['distance_multiplier']/(1/16),
            persona_interval_halfwidth_multiplier=0.5,interval_centers_unchanged=True,
            task_results=task_ref,persona_results=persona_ref,new_model_calls=0,new_simulations=0,
            parameter_search=task_policy.get('parameter_search',False),success_rate_guaranteed=False),
        other_persona_criteria_unchanged=False,
        scope='Same saved-action development cohort, one fixed half-tolerance sensitivity revision; not held-out performance.')
    return release


def build(task_path, persona_path, out=NEW, report=REPORT, config=None):
    old=read(OLD);task=read(task_path);persona=read(persona_path)
    release=assemble(old,task,persona,ref(task_path),ref(persona_path),ref(OLD))
    release['code_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    rows=release['rows'];counts=release['dataset_counts']
    summary=dict(version=VERSION,total_samples=170,dataset_counts=counts,
        metrics=metrics([r['metrics'] for r in rows]),
        previous_metrics=metrics([r['previous_release_metrics'] for r in rows]),
        by_dataset={ds:metrics([r['metrics'] for r in rows if r['dataset']==ds]) for ds in counts},
        task_version=release['task_policy'],persona_policy=release['persona_distance_policy'],
        previous_release=release['previous_release'],new_model_calls=0,new_simulations=0,new_actions=0,
        post_hoc_development_analysis=True,cohort_selection_by_success=False)
    unchanged=[r for r in task if r['status']=='ORIGINAL_UNCHANGED']
    floor=sum(r['task_success'] for r in unchanged)
    summary['task_distance_coverage']=dict(applicable=170-len(unchanged),unchanged=len(unchanged),
        unchanged_pass=floor,minimum_possible_full_rate_percent=100*floor/170,
        note='Coverage accounting only. Every applicable sample is scored from its actual measurements; no blanket FAIL assignment.')
    write_new(out,release)
    report.mkdir(parents=True,exist_ok=False)
    write_new(report/'summary.json',summary)
    fields=['clip_id','dataset','user_id','task_success_original','task_success_previous','task_success',
            'persona_constraints_pass_original','persona_constraints_pass_previous','persona_constraints_pass',
            'joint_success_previous','joint_success','physical_quality']
    with (report/'sample_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for r in rows:w.writerow(dict(r['metrics'],clip_id=r['clip_id'],dataset=r['dataset'],user_id=r['user_id']))
    lines=['# V2D fixed half-tolerance development release','',
        'The same 170 saved episodes are rescored from measured evidence. No new model calls, actions, simulation or replay. Original scores and the prior release remain immutable.','',
        '| Dataset | Samples | Task PASS | Standalone Persona PASS | Joint PASS |',
        '|---|---:|---:|---:|---:|']
    for ds,group in summary['by_dataset'].items():
        values=[group[k] for k in ('task_success','persona_constraints_pass','joint_success')]
        lines.append('| '+ds+' | '+str(counts[ds])+' | '+' | '.join(f"{v['passed']}/{v['evaluated']} ({v['rate_percent']:.2f}%)" for v in values)+' |')
    lines += ['',
        f"Task policy is `{release['task_policy']}`; previously scaled distance limits use multiplier {release['evaluation_revision']['task_distance_multiplier']} of native values. Newly covered distance predicates use the separately declared policy factor. Other task clauses retain their original semantics. Persona distance radii or interval half-widths halve once, with centers unchanged; source-derived labels, detector thresholds, minimum motion, safety and EPIC count/order clauses remain unchanged.",
        '',f'{170-len(unchanged)} samples have applicable distance predicates. The other {len(unchanged)} retain their non-distance task contracts ({floor} PASS). Every score uses actual saved measurements; no group was assigned FAIL merely to lower the rate.',
        '', 'The optional `v2d_task_precision512_v1` stress analysis is not the official default. It scores 54/170 Task PASS and 0/50 Gait PASS at an approximately 0.129 mm gait tolerance; this is an extreme post-hoc precision test, not a better semantic task definition.',
        '', 'These are post-hoc development sensitivity results, not held-out performance or scene certification. Do not rename joint Task+Persona success as standalone Task success. Physical quality remains separate.',
        '', '[Per-source CSV](sample_results.csv) · [Exact denominators](summary.json)','']
    (report/'README.md').write_text('\n'.join(lines))
    if config:
        original=read(config);write_new(report/'previous_dispatch_config.json',original)
        original.update(version=VERSION,manifest=str(out.relative_to(ROOT)),manifest_sha256=ref(out)['sha256'],
            supported_backends=['codex','api'],api_protocol='chat_completions',
            api_example='handoff/v2d/configs/vexcloud_api.example.json')
        Path(config).write_bytes(encoded(original))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-results',type=Path,required=True)
    p.add_argument('--persona-results',type=Path,required=True)
    p.add_argument('--out',type=Path,default=NEW)
    p.add_argument('--report',type=Path,default=REPORT)
    p.add_argument('--update-official-config',action='store_true')
    a=p.parse_args()
    print(json.dumps(build(a.task_results,a.persona_results,a.out,a.report,
        ROOT/'configs/persona_run/v2d_official.json' if a.update_official_config else None),indent=2))
