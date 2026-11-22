#!/usr/bin/env python3
"""Aggregate versioned offline sidecars without changing model trials or scores."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boolean(value):
    if value in (True, 'True'):
        return True
    if value in (False, 'False'):
        return False
    if value is None or value == '':
        return None
    raise ValueError('Expected a measured boolean or missing value')


def summarize(rows):
    scored = [r for r in rows if r['status'] == 'SCORED']
    if any(type(r['persona_success']) is not bool or type(r['task_success']) is not bool for r in scored):
        raise ValueError('SCORED needs explicit measured task and persona outcomes')
    if any(r['persona_success'] and not r['task_success'] for r in scored):
        raise ValueError('Joint persona success cannot pass a failed task')
    successes = sum(r['persona_success'] for r in scored)
    return dict(candidate_count=len(rows), scored=len(scored), joint_pass=successes,
                joint_fail=len(scored)-successes,
                success_rate_percent=100.0*successes/len(scored) if scored else None,
                unscored=len(rows)-len(scored), statuses=dict(Counter(r['status'] for r in rows)))


def preferred_compatible(original, adapter):
    if original.get('status') == 'SCORED':
        return original
    return adapter if adapter.get('status') == 'SCORED' else {}


def collect(summary_paths, snapshot):
    rows, keys = [], set()
    selected = {int(r['clip_id']): r for r in snapshot}
    for path in summary_paths:
        package = json.loads(Path(path).read_text())
        if any(package.get(key, 0) for key in
               ('api_calls', 'new_api_calls', 'new_model_calls', 'paid_api_calls', 'simulations',
                'new_simulations', 'new_replays', 'new_trials')):
            raise ValueError('Offline aggregate cannot include new API or simulation executions')
        for original in package['rows']:
            row = dict(original)
            # Family reports may use a typed artifact rather than a plain path.
            artifact = row.get('source_run')
            if isinstance(artifact, dict):
                if artifact.get('sha256') != row.get('source_run_sha256'):
                    raise ValueError('Source artifact hash disagrees with the episode hash')
                row['source_run'] = artifact['path']
            number = int(row['clip_id'])
            mode = row['criteria_mode']
            key = number, mode
            if key in keys:
                raise ValueError(f'Duplicate source/criterion version: {key}')
            keys.add(key)
            source = selected[number]
            row['dataset'] = source['dataset']
            row['input_summary'] = str(path)
            row['input_summary_sha256'] = sha(path)
            if row['status'] == 'SCORED':
                if (row['source_run'] != source['report']
                        or row['source_run_sha256'] != source['run_sha256']
                        or sha(row['source_run']) != source['run_sha256']):
                    raise ValueError(f'Offline result belongs to a different episode: {number}')
                if row['task_success'] is not boolean(source['task']):
                    raise ValueError(f'Offline result changed task success: {number}')
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--coverage', type=Path, required=True)
    p.add_argument('--summary', type=Path, action='append', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    snapshot = list(csv.DictReader(args.snapshot.open()))
    coverage = list(csv.DictReader(args.coverage.open()))
    candidates = {int(r['clip_id']) for r in coverage if r['criteria_available'] == 'True'}
    rows = collect(args.summary, snapshot)
    if not {r['clip_id'] for r in rows} <= candidates:
        raise ValueError('Unexpected source outside the frozen implemented-criterion cohort')
    groups = {mode: summarize([r for r in rows if r['criteria_mode'] == mode])
              for mode in sorted({r['criteria_mode'] for r in rows})}
    by_dataset = [dict(dataset=d, criteria_mode=mode,
                       **summarize([r for r in rows if r['dataset'] == d and r['criteria_mode'] == mode]))
                  for d in sorted({r['dataset'] for r in rows}) for mode in groups
                  if any(r['dataset'] == d and r['criteria_mode'] == mode for r in rows)]
    report = dict(schema='v2d.offline_persona_summary.v1', api_calls=0, simulations=0, new_trials=0,
                  snapshot_sha256=sha(args.snapshot), coverage_sha256=sha(args.coverage),
                  original_candidate_count=len(candidates),
                  candidate_ids_without_any_sidecar=sorted(candidates-{r['clip_id'] for r in rows}),
                  by_criterion_mode=groups, by_dataset=by_dataset,
                  task_scores_unchanged=True, scene_acceptance_inferred=False,
                  scope='Separate criterion versions; never pool them as extra trials. '
                        'Unscored/blocked rows are not model failures. '
                        'Model success is not scene acceptance. Retrospective development analysis only.')
    # One source row for coverage; fixed compatibility priority, never best score.
    coverage_rows = []
    for number in sorted(candidates):
        versions = {r['criteria_mode']: r for r in rows if int(r['clip_id']) == number}
        original = versions.get('ORIGINAL_FROZEN', {})
        adapter = versions.get('VERSIONED_NATIVE_ADAPTER', {})
        chosen = preferred_compatible(original, adapter)
        coverage_rows.append(dict(clip_id=number,
            dataset=next(r['dataset'] for r in snapshot if int(r['clip_id']) == number),
            original_status=original.get('status', 'NO_SIDECAR'),
            original_persona_success=original.get('persona_success'),
            adapter_status=adapter.get('status', 'NOT_APPLICABLE'),
            adapter_persona_success=adapter.get('persona_success'),
            proposed_development_mode=chosen.get('criteria_mode'),
            proposed_development_joint_success=chosen.get('persona_success'),
            source_run=chosen.get('source_run', original.get('source_run'))))
    proposed = [r for r in coverage_rows if type(r['proposed_development_joint_success']) is bool]
    passed = sum(r['proposed_development_joint_success'] for r in proposed)
    report['proposed_development_coverage'] = dict(
        rule='Prefer compatible original criterion; otherwise separately versioned native adapter. Never choose by PASS.',
        scored=len(proposed), joint_pass=passed,
        success_rate_percent=100.0*passed/len(proposed) if proposed else None,
        scope='Mixed-version retrospective development protocol; not original-only or held-out performance')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.out/'rows.json').write_text(json.dumps(rows, indent=2)+'\n')
    fields = ['clip_id', 'dataset', 'criteria_mode', 'status', 'task_success', 'persona_success',
              'failure_reason', 'source_run', 'source_run_sha256', 'input_summary', 'input_summary_sha256']
    with (args.out/'sample_scores.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    with (args.out/'source_coverage_143.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(coverage_rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(coverage_rows)
    # Export a single public future-input pointer per source. Old actor requests
    # are immutable; these new inputs must never imply historical conditioning.
    inputs = {}
    root = Path(__file__).resolve().parents[1]
    for row in rows:
        artifact = row.get('future_persona_input')
        if not artifact:
            continue
        path = Path(artifact['path']).resolve()
        if sha(path) != artifact['sha256']:
            raise ValueError('Future persona input hash changed')
        item = dict(clip_id=int(row['clip_id']), dataset=row['dataset'],
                    path=str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                    sha256=artifact['sha256'], future_input_not_original_request=True)
        previous = inputs.get(item['clip_id'])
        if previous and previous != item:
            raise ValueError('Multiple conflicting future inputs for one source')
        inputs[item['clip_id']] = item
    (args.out/'future_persona_inputs.json').write_text(json.dumps(dict(
        scope='Public source facts and independent support features for FUTURE model requests only',
        rows=[inputs[n] for n in sorted(inputs)]), indent=2)+'\n')
    per_source = {r['clip_id']: r for r in coverage_rows}
    inventory = []
    for source in snapshot:
        n = int(source['clip_id'])
        saved = per_source.get(n, {})
        status = ('NOT_SELECTED' if not boolean(source['selected']) else
                  'NO_IMPLEMENTED_SOURCE_PERSONA_CRITERION' if n not in candidates else
                  'SCORED' if type(saved.get('proposed_development_joint_success')) is bool else
                  'NO_VALID_SAVED_EXECUTION' if not boolean(source['valid']) else
                  'CRITERION_OR_MEASUREMENT_NOT_SCORED')
        inventory.append(dict(clip_id=n, dataset=source['dataset'], selected=source['selected'],
            valid_saved_execution=source['valid'], original_task_success=source['task'],
            original_physical_success=source['physical'], persona_coverage_status=status,
            original_criterion_status=saved.get('original_status', 'NO_IMPLEMENTED_CRITERION'),
            development_criterion_mode=saved.get('proposed_development_mode'),
            development_joint_success=saved.get('proposed_development_joint_success'),
            future_persona_input=inputs.get(n, {}).get('path'),
            scene_acceptance='NOT_DERIVED_FROM_MODEL_OUTCOME', original_run=source['report']))
    with (args.out/'source_coverage_700.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(inventory[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(inventory)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
