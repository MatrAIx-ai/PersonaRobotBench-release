#!/usr/bin/env python3
"""Combine CPU-only source-persona/prompt reviews without changing old trials.

Task outcomes and persona-constraint outcomes have independent denominators.
Unknown measurements never become failures. New prompts are future inputs, not
retroactive evidence that old actions were conditioned on those prompts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def outcome(value):
    if value is True or value == 'True':
        return True
    if value is False or value == 'False':
        return False
    if value is None or value == '':
        return None
    raise ValueError('Outcome must be boolean or explicitly unknown')


def rate(values):
    measured = [v for v in values if type(v) is bool]
    return dict(passed=sum(measured), evaluated=len(measured), unknown=len(values)-len(measured),
                rate_percent=100*sum(measured)/len(measured) if measured else None)


def original_persona(root=ROOT):
    """Read independent predicate outcomes, not the legacy joint-success field."""
    rows = {}
    for family in ('gait', 'ntu'):
        path = root/f'reports/v2d_offline_persona_20261114/{family}/run04/summary.json'
        for row in json.loads(path.read_text())['rows']:
            if row['criteria_mode'] != 'ORIGINAL_FROZEN' or row['status'] != 'SCORED':
                raise ValueError('Expected the completed original-rule audit')
            if family == 'gait':
                value = row['score'].get('constraint_pass')
                if type(value) is not bool:
                    raise ValueError('Gait needs an explicit independently measured constraint outcome')
            else:
                checks = row['original_score']['checks']
                if not checks or any(c['status'] not in ('PASS', 'FAIL') for c in checks):
                    raise ValueError('Original NTU constraint outcome is unmeasured')
                value = all(c['status'] == 'PASS' for c in checks)
            if row['persona_success'] != (value and row['task_success']):
                raise ValueError('Independent and joint outcomes disagree')
            rows[int(row['clip_id'])] = dict(persona=value, source_run_sha256=row['source_run_sha256'])
    return rows


def load_review(path):
    package = json.loads(Path(path).read_text())
    for key in ('api_calls', 'new_api_calls', 'model_calls', 'new_model_calls',
                'paid_api_calls', 'simulations', 'new_simulations', 'simulator_calls',
                'new_trials', 'new_replays', 'replays', 'new_reconstructions'):
        if package.get(key, 0):
            raise ValueError('This report must contain no new model, simulator or replay work')
    rows = {}
    for row in package['rows']:
        number = int(row['clip_id'])
        if number in rows:
            raise ValueError('Duplicate source within review')
        rows[number] = row
    return rows


def combine(snapshot, history, manipulation, thresholds, baseline):
    original = {int(r['clip_id']): r for r in snapshot}
    if len(original) != len(snapshot) or set(original) != set(range(1, 701)):
        raise ValueError('Expected the complete unique 700-source catalog')
    if set(history) & set(manipulation) or set(history) | set(manipulation) != set(original):
        raise ValueError('Prompt/persona reviews must cover every source once')
    valid = {n for n, r in original.items() if outcome(r['valid']) is True}
    if set(thresholds) != valid:
        raise ValueError('Task sensitivity must account for every valid saved execution exactly once')
    rows = []
    for n, source in original.items():
        review = history.get(n, manipulation.get(n))
        sensitivity = thresholds.get(n, {})
        if review['dataset'] != source['dataset']:
            raise ValueError('Review belongs to a different dataset')
        task = outcome(source['task']) if n in valid else None
        if n in valid and sensitivity['task_success_original'] is not task:
            raise ValueError('Task sensitivity changed the original task outcome')
        if n in valid and sensitivity.get('source_run_sha256') != source['run_sha256']:
            raise ValueError('Task sensitivity belongs to a different saved episode')
        if n in baseline and baseline[n]['source_run_sha256'] != source['run_sha256']:
            raise ValueError('Persona result belongs to a different original episode')
        strict = sensitivity.get('strict_task_success')
        if strict is not None and type(strict) is not bool:
            raise ValueError('Strict task outcome must be measured or unknown')
        if strict is True and task is not True:
            raise ValueError('A stricter conjunction cannot turn original task failure into success')
        persona = review.get('persona_constraints_pass')
        if persona is not None and type(persona) is not bool:
            raise ValueError('Persona outcome must be independent measured boolean or unknown')
        development = review.get('development_persona_constraints_pass')
        if development is not None and type(development) is not bool:
            raise ValueError('Development persona outcome must be a separate measured boolean or unknown')
        rows.append(dict(clip_id=n, dataset=source['dataset'], selected=outcome(source['selected']),
            valid_saved_execution=n in valid, task_success_original=task,
            persona_constraints_original=baseline.get(n, {}).get('persona'),
            strict_task_success=strict, task_sensitivity_status=sensitivity.get('status', 'NO_VALID_SAVED_EXECUTION'),
            reviewed_persona_constraints_pass=persona, criterion_status=review.get('criterion_status'),
            development_persona_constraints_pass=development,
            criterion_path=review.get('criterion_path'), prompt_path=review.get('prompt_path'),
            public_input_path=review.get('public_input_path'),
            missing_components=review.get('missing_components'),
            new_prompt_was_used_for_saved_action=False,
            source_run=source['report'], source_run_sha256=source['run_sha256']))
    return rows


def summarize(rows):
    groups = []
    for dataset in sorted({r['dataset'] for r in rows})+['TOTAL']:
        subset = [r for r in rows if dataset == 'TOTAL' or r['dataset'] == dataset]
        valid = [r for r in subset if r['valid_saved_execution']]
        groups.append(dict(dataset=dataset, sources=len(subset), valid_executions=len(valid),
            original_task=rate([r['task_success_original'] for r in valid]),
            original_persona=rate([r['persona_constraints_original'] for r in valid]),
            task_sensitivity=rate([r['strict_task_success'] for r in valid]),
            reviewed_persona=rate([r['reviewed_persona_constraints_pass'] for r in valid])))
        groups[-1]['separate_development_persona']=rate([r.get('development_persona_constraints_pass') for r in valid])
        groups[-1]['original_task_on_sensitivity_cohort']=rate([
            r['task_success_original'] for r in valid if r['strict_task_success'] is not None])
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, default=ROOT/'reports/v2d_paused_summary_20261114/sample_status_700.csv')
    p.add_argument('--history', type=Path, required=True)
    p.add_argument('--manipulation', type=Path, required=True)
    p.add_argument('--task-thresholds', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    paths = [args.snapshot, args.history, args.manipulation, args.task_thresholds,
             ROOT/'reports/v2d_offline_persona_20261114/gait/run04/summary.json',
             ROOT/'reports/v2d_offline_persona_20261114/ntu/run04/summary.json']
    hashes = {str(path.resolve()): sha(path) for path in paths}
    rows = combine(list(csv.DictReader(args.snapshot.open())), load_review(args.history),
                   load_review(args.manipulation), load_review(args.task_thresholds), original_persona())
    if hashes != {str(path.resolve()): sha(path) for path in paths}:
        raise ValueError('An input review changed during aggregation')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'sample_review_700.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k,v in row.items()})
    report = dict(schema='v2d.criteria_prompt_review.v1', api_calls=0, simulations=0,
                  new_trials=0, inputs=hashes, by_dataset=summarize(rows),
                  scope='Task and persona are independent metrics. New criteria/prompt versions are retrospective development artifacts. '
                        'Unknowns are not failures. No target success-rate fitting, old-score replacement or claim that old actions used new prompts.')
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    flat=[]
    for group in report['by_dataset']:
        item={k:group[k] for k in ('dataset','sources','valid_executions')}
        for metric in ('original_task','original_persona','task_sensitivity','reviewed_persona',
                       'separate_development_persona','original_task_on_sensitivity_cohort'):
            item.update({metric+'_'+k:v for k,v in group[metric].items()})
        flat.append(item)
    with (args.out/'dataset_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(flat)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
