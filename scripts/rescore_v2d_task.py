#!/usr/bin/env python3
"""Apply the released V2D precision policy without inference or simulation."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from v2d_task_precision import ROOT, VERSION, POLICY_FACTORS, ArchiveInputs, archive_adapter, policy_path, attach_persona, digest, load_policy, score, score_archive, summarize


def historical(policy, helper, persona_paths=()):
    path = ROOT / policy['calibration_manifest']
    raw = path.read_bytes()
    if digest(raw) != policy['calibration_manifest_sha256']:
        raise ValueError('Frozen historical cohort changed')
    baseline = json.loads(raw)
    rows = []
    for old in baseline['rows']:
        inputs = helper.Inputs(old['input_sha256'])
        run = inputs.read(old['source_run'], old['source_run_sha256'])
        if run['clip_id'] != old['clip_id']:
            raise ValueError('Historical source identity changed')
        base = dict(clip_id=old['clip_id'], dataset=old['dataset'],
                    source_run=old['source_run'], source_run_sha256=old['source_run_sha256'],
                    task_success_original=old['task_success_original'], physical_quality=run.get('physical_quality'),
                    valid_executions=1, original_native_valid_executions=run.get('valid_executions'),
                    evaluation_validity='FROZEN_403_TERMINAL_AUDIT',
                    historical_terminal_recovery=run.get('valid_executions') != 1,
                    validity_manifest_sha256=policy['calibration_manifest_sha256'])
        # This manifest's unsupported rows define unchanged legacy contracts.
        # No outcome is used to choose the applicable adapter or its multiplier.
        adapter = old.get('adapter') if old['status'] == 'EVALUATED' else None
        result = score(base, run, inputs, adapter, helper)
        if adapter is None:
            result['nonapplication_reason'] = old['rationale']
        attach_persona(result, persona_paths)
        rows.append(result)
    return rows


def historical_persona(rows):
    """Read the previously measured standalone constraint; no persona rescore."""
    path = ROOT/'reports/v2d_offline_persona_20261114/final_v2/rows.json'
    raw = path.read_bytes()
    by_run = {}
    for entry in json.loads(raw):
        if entry.get('status') != 'SCORED':
            continue
        key = (entry['clip_id'], entry['source_run_sha256'])
        old = by_run.get(key)
        if old is None or entry['criteria_mode'] == 'ORIGINAL_FROZEN':
            by_run[key] = entry
    for row in rows:
        entry = by_run.get((row['clip_id'],row['source_run_sha256']))
        if not entry or row.get('persona_score_evidence'):
            continue
        scored = entry.get('score',entry.get('original_score',{}))
        checks = scored.get('checks',[])
        value = scored.get('constraint_pass')
        if type(value) is not bool and checks and all(c.get('status') in ('PASS','FAIL') for c in checks):
            value = all(c['status']=='PASS' for c in checks)
        if type(value) is bool:
            row.update(persona_constraints_pass=value,
                       persona_score_evidence=dict(path=str(path),sha256=digest(raw),criterion_mode=entry['criteria_mode'],source_run_sha256=entry['source_run_sha256']))
            attach_persona(row, [])


def archives_from_batches(paths):
    archives = []
    omitted = []
    bindings = []
    for path in paths:
        path = Path(path).resolve()
        path = path/'batch.json' if path.is_dir() else path
        raw = path.read_bytes(); ledger = json.loads(raw)
        bindings.append(dict(path=str(path),sha256=digest(raw)))
        for item in ledger.get('runs',[]):
            entry = item.get('archive') or {}
            target = entry.get('archive_dir')
            if target:
                target = Path(target)
                archives.append(target if target.is_absolute() else ROOT/target)
            else:
                omitted.append(dict(clip_id=item.get('clip_id'),dataset=item.get('dataset','unknown'),name=item.get('name'),status='NO_ACTION_ARCHIVE',
                                    reason=item.get('runner_error') or 'No bound archive in batch ledger',
                                    valid_executions=item.get('valid_executions'),task_success=None,
                                    batch_path=str(path),batch_sha256=digest(raw)))
    return archives, omitted, bindings


def save(out, value):
    with out.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def official_saved(path, policy, helper):
    """Re-score exact official reference episodes; never choose a new action.

    Recorded scalar predicates use their original frozen checker. Signing uses
    the whole saved measurement sequence because a nearest contact alone cannot
    establish temporal task success. The previous policy must reproduce first.
    """
    path = Path(path).resolve()
    raw = path.read_bytes()
    release = json.loads(raw)
    old_version = release['task_policy']
    old_policy, old_hash, old_helper = load_policy(old_version)
    if old_hash != release['task_policy_sha256']:
        raise ValueError('Official source task policy changed')
    source_rows = release['rows']
    baseline_raw = (ROOT / old_policy['calibration_manifest']).read_bytes()
    if digest(baseline_raw) != old_policy['calibration_manifest_sha256']:
        raise ValueError('Original audit archive bindings changed')
    archive_records = {(r['clip_id'], r['source_run_sha256']): r for r in json.loads(baseline_raw)['rows']}
    ids = [r['clip_id'] for r in source_rows]
    if len(ids) != release['sample_count'] or len(set(ids)) != len(ids) or sorted(ids) != sorted(release['clip_ids']):
        raise ValueError('Official cohort source IDs are inconsistent')
    rows = []
    for entry in source_rows:
        old = entry['metrics']
        if old['clip_id'] != entry['clip_id'] or old['dataset'] != entry['dataset']:
            raise ValueError('Official metric identity differs from source row')
        run_ref = entry['reference'].get('source_run')
        if run_ref is not None and run_ref['sha256'] != old['source_run_sha256']:
            raise ValueError('Official metric refers to a different episode')
        if type(old.get('task_success')) is not bool or old.get('valid_executions') != 1:
            raise ValueError('Official reference must have a valid measured task result')
        adapter = old.get('adapter')
        if adapter:
            def evaluate(selected_policy, selected_helper):
                if old.get('archive'):
                    result = score_archive(old['archive'], selected_policy, selected_helper)
                    if result['archive_manifest_sha256'] != old['archive_manifest_sha256']:
                        raise ValueError('Original reference archive changed')
                else:
                    inputs = selected_helper.Inputs(old['precision_input_sha256'])
                    run = inputs.read(run_ref['path'], run_ref['sha256'])
                    result = score(dict(old), run, inputs, adapter, selected_helper)
                if result['clip_id'] != entry['clip_id'] or result['source_run_sha256'] != old['source_run_sha256']:
                    raise ValueError('Precision evaluator selected a different reference')
                return result
            reproduced = evaluate(old_policy, old_helper)
            if reproduced['task_success'] is not old['task_success']:
                raise ValueError(f"Previous task result does not reproduce: {entry['clip_id']}")
            result = evaluate(policy, helper)
            result['previous_policy_reproduced'] = True
        elif getattr(helper, 'EXTRA_MODULES', []):
            if entry['dataset'] == 'arctic':
                extra = next(m for m in helper.EXTRA_MODULES if hasattr(m, 'rescore_official_row'))
                class References:
                    def __init__(self): self.inputs = helper.Inputs()
                    def read(self, ref): return self.inputs.read(ref['path'], ref['sha256'])
                references = References()
                detail = extra.rescore_official_row(entry, references)
                references.inputs.verify()
                result = copy.deepcopy(old)
                result.update(task_version=policy['version'], adapter=detail['adapter'],
                              status='PRECISION_EVALUATED', precision_checks=detail,
                              task_success=helper.strict_joint(old['task_success_original'], detail['modified_checker_success']),
                              precision_input_sha256=dict(references.inputs.hashes),
                              previous_policy_reproduced='ORIGINAL_TASK_AND_AUTHENTICATED_CHECKER_REPRODUCED')
                result['task_success_precision'] = result['task_success']
            elif old.get('archive'):
                result = score_archive(old['archive'], policy, helper)
                if result['archive_manifest_sha256'] != old['archive_manifest_sha256']:
                    raise ValueError('Reference archive changed')
                result['previous_policy_reproduced'] = 'ORIGINAL_TASK_RETAINED'
            elif (entry['clip_id'], old.get('source_run_sha256')) in archive_records:
                # Original 403-audit metadata binds the immutable action archive.
                record = archive_records[(entry['clip_id'], old['source_run_sha256'])]
                candidates = [(p,h) for p,h in record['input_sha256'].items() if p.endswith('/manifest.json')]
                if len(candidates) != 1:
                    raise ValueError('Expected one authenticated historical action archive')
                archive_manifest_path, expected = candidates[0]
                if digest(Path(archive_manifest_path).read_bytes()) != expected:
                    raise ValueError('Original historical action archive changed')
                from v2d_action_archive import load_archive
                archive = load_archive(Path(archive_manifest_path).parent)
                run_raw = archive.read_bytes('run.json'); run = json.loads(run_raw)
                if digest(run_raw) != old['source_run_sha256'] or run['clip_id'] != entry['clip_id']:
                    raise ValueError('Historical archive identifies a different execution')
                inputs = ArchiveInputs(archive, helper)
                selected = archive_adapter(run, inputs, entry['dataset'], helper)
                result = score(dict(old), run, inputs, selected, helper)
                result.update(archive=str(Path(archive_manifest_path).parent), archive_manifest_sha256=expected,
                              previous_policy_reproduced='ORIGINAL_TASK_RETAINED',
                              frozen_code_dependencies=inputs.code_bindings)
            else:
                result = copy.deepcopy(old)
                result.update(task_version=policy['version'], status='ORIGINAL_UNCHANGED', adapter=None,
                              task_success_precision=None, previous_policy_reproduced='NO_UPPER_DISTANCE_ACCEPTANCE_PREDICATE')
        else:
            result = copy.deepcopy(old)
            result.update(task_version=policy['version'], status='ORIGINAL_UNCHANGED',
                          task_success_precision=None, adapter=None,
                          reason='Outside the four declared maximum-distance adapters; other task conditions retained',
                          previous_policy_reproduced='NOT_APPLICABLE_NO_DISTANCE_CHANGE')
        result['task_success_previous'] = old['task_success']
        result['previous_task_version'] = old_version
        result['persona_constraints_pass'] = old.get('persona_constraints_pass')
        result['persona_constraints_pass_original'] = old.get('persona_constraints_pass_original')
        attach_persona(result, [])
        result['joint_success'] = result['joint_success_official']
        result['official_reference_manifest'] = dict(path=str(path), sha256=digest(raw))
        rows.append(result)
    if path.read_bytes() != raw:
        raise ValueError('Official source manifest changed during scoring')
    return rows


def run(out, archives=(), batches=(), scope='full_v2d', persona_paths=(), *, task_version=VERSION, official_manifest=None):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError('Use a fresh output directory; original analyses are immutable')
    policy, policy_hash, helper = load_policy(task_version)
    if official_manifest and (archives or batches or persona_paths):
        raise ValueError('Official reference selection cannot be combined with other episodes or persona scores')
    selected, omitted, ledger = archives_from_batches(batches)
    selected += [Path(p).resolve() for p in archives]
    seen = set(); seen_episodes = set(); rows = []
    mode = ('OFFICIAL_SAVED_REFERENCE_COHORT' if official_manifest else
            'EXPLICIT_ARCHIVES' if archives or batches else 'HISTORICAL_DEVELOPMENT_COHORT')
    for path in selected:
        # Repeated references to the exact same immutable attempt count once.
        identity = digest((path/'manifest.json').read_bytes())
        if identity in seen:
            continue
        seen.add(identity)
        result=score_archive(path, policy, helper, persona_paths)
        episode=(result['clip_id'],result['source_run_sha256'])
        if episode in seen_episodes:continue
        seen_episodes.add(episode);rows.append(result)
    if mode == 'OFFICIAL_SAVED_REFERENCE_COHORT':
        rows = official_saved(official_manifest, policy, helper)
    elif mode == 'HISTORICAL_DEVELOPMENT_COHORT':
        rows = historical(policy, helper, persona_paths)
        historical_persona(rows)
    else:
        missing_seen=set()
        for row in omitted:
            key=(row['batch_sha256'],row['clip_id'],row['name'])
            if key not in missing_seen:rows.append(row);missing_seen.add(key)
    summary = summarize(rows,scope,policy['version'])
    summary.update(created_utc=datetime.now(timezone.utc).isoformat(),input_mode=mode,
                   policy_sha256=policy_hash,batch_inputs=ledger,missing_archive_rows=omitted,
                   new_model_calls=0,new_simulations=0,new_replays=0,
                   native_termination_version='original',original_artifacts_modified=False,
                   physical_controls_requalified=False,success_rate_target_enforced=False,
                   code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                   scorer_source_sha256={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in
                       [Path(__file__),ROOT/'scripts/v2d_task_precision.py',ROOT/policy['helper_path']]})
    # Failed rescoring is visible rather than silently changing the denominator.
    summary['unavailable_precision_rows'] = [r['clip_id'] for r in rows if r['status']=='PRECISION_UNAVAILABLE']
    if official_manifest:
        summary['previous_task_success'] = {ds: dict(passed=sum(r['task_success_previous'] for r in rows if r['dataset']==ds),
                                                   evaluated=sum(r['dataset']==ds for r in rows))
                                            for ds in summary['by_dataset']}
        summary['changed_task_ids'] = [r['clip_id'] for r in rows if r['task_success'] is not r['task_success_previous']]
        summary['distance_applicable_ids'] = [r['clip_id'] for r in rows if r.get('adapter')]
        summary['persona_criteria_modified'] = False
    out.mkdir(parents=True,exist_ok=False)
    (out/'policy.json').write_bytes(policy_path(task_version).read_bytes())
    save(out/'summary.json',summary);save(out/'sample_results.json',rows)
    fields=['clip_id','dataset','condition','task_version','previous_task_version','status','task_success_original','task_success_previous','task_success_precision',
            'task_success','persona_constraints_pass','joint_success_original','joint_success_official',
            'physical_quality','source_run_sha256','reason']
    with (out/'sample_results.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    lines=['# V2D task distance results','',f"Policy: `{policy['version']}` · scope: `{scope}` · inputs: `{mode}`",'',
           'Original native termination and all original actions/results remain unchanged. Persona is independent; joint success uses the stated task version.','',
           '| Dataset | Original Task | Precision subset Task | Official full-V2D Task | Standalone Persona | Joint official |',
           '|---|---:|---:|---:|---:|---:|']
    for ds,metrics in summary['by_dataset'].items():
        cells=[]
        for key in ['task_success_original','task_success_precision','task_success','persona_constraints_pass','joint_success_official']:
            item=metrics[key];cells.append(f"{item['passed']}/{item['evaluated']}" if item['evaluated'] else 'N/A')
        lines.append('| '+ds+' | '+' | '.join(cells)+' |')
    full=summary['metrics']['task_success'];strict=summary['metrics']['task_success_precision']
    lines+=['',f"Full-V2D Task: {full['passed']}/{full['evaluated']} ({full['rate_percent']}%). Precision subset: {strict['passed']}/{strict['evaluated']} ({strict['rate_percent']}%).",'',
            'The historical multiplier was selected after observing the disclosed development curve. It does not guarantee 40% on the full cohort or any new model. Unchanged contracts and unavailable measurements remain explicitly distinguishable.', '',
            '[Per-episode rows](sample_results.csv) · [Exact checks and hashes](sample_results.json) · [Metric denominators](summary.json)','']
    (out/'README.md').write_text('\n'.join(lines))
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--archive',type=Path,nargs='+',default=[])
    parser.add_argument('--batch',type=Path,nargs='+',default=[])
    parser.add_argument('--persona-score',type=Path,nargs='+',default=[])
    parser.add_argument('--scope',choices=('full_v2d','precision_only'),default='full_v2d')
    parser.add_argument('--task-version',choices=tuple(POLICY_FACTORS),default=VERSION)
    parser.add_argument('--official-manifest',type=Path,help='Re-score only the exact saved reference episodes in this official manifest')
    args=parser.parse_args(argv)
    result=run(args.out,args.archive,args.batch,args.scope,args.persona_score,
               task_version=args.task_version,official_manifest=args.official_manifest)
    print(json.dumps({k:result[k] for k in ('task_version','scope','total_rows','primary','unavailable_precision_rows','new_model_calls','new_simulations')},indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
