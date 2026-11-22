#!/usr/bin/env python3
"""Offline v2.1 correction: executed-work window and explicit unknown results.

No native execution, prompt, source bound, detector or v1/v2 result is changed.
Freeze the implementation/source-only declaration before scoring into fresh
directories. Completed episodes are retrospective comparisons, not new trials.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import actionsense_persona20 as pilot


def measured_work(trace, events):
    """Keep every positive-duration peel, including failed physical attempts."""
    work = []
    for event in events:
        if event.get('action', {}).get('skill') != 'peel_strip':
            continue
        start, end = event['start_s'], event['end_s']
        pilot.require(np.isfinite(start) and np.isfinite(end) and end >= start,
                      'Invalid peeling event time interval')
        if end > start:
            work.append(event)
    pilot.require(work, 'No positive-duration peeling work; persona is unmeasurable')
    start = min(e['start_s'] for e in work)
    end = max(e['end_s'] for e in work)
    frames = [f for f in trace if start <= f['t'] <= end]
    t = np.array([f['t'] for f in frames])
    xyz = np.array([f['native_tool_position_m'] for f in frames])
    return t, xyz, dict(start_s=start, end_s=end, frames=len(frames),
                       interior_frames_removed=0, executed_peel_actions=len(work))


def optional_pause_fraction(trace,events,alpha=.1):
    # Exact v2 formula; only the window selector is replaced. A structural
    # regression compares this function with the frozen v2 implementation.
    t,xyz,window=measured_work(trace,events)
    frames=[f for f in trace if window['start_s']<=f['t']<=window['end_s']]
    diagnostic=pilot.low_motion_fraction(t,xyz,alpha)
    grid=t[0]+np.arange(int(np.floor((t[-1]-t[0])*30))+1)/30.
    points=np.stack([np.interp(grid,t,xyz[:,k]) for k in range(3)],axis=1)
    smooth=(points[:-2]+points[1:-1]+points[2:])/3
    speeds=np.linalg.norm(np.diff(smooth,axis=0),axis=1)*30
    centers=(grid[1:-2]+grid[2:-1])/2
    phases=np.array([f['phase'] for f in frames])
    labels=phases[np.searchsorted(t,centers,side='right')-1]
    eligible=np.isin(labels,['hold','observe'])
    low=speeds<alpha*diagnostic['p95_speed_m_s']
    return dict(value=float(np.mean(eligible & low)),alpha=alpha,
      optional_intervals=int(eligible.sum()),optional_low_motion_intervals=int((eligible & low).sum()),
      intervals=len(speeds),full_tool_low_motion_fraction=diagnostic['value'],
      p95_speed_m_s=diagnostic['p95_speed_m_s'],window=window)


def evaluate(trace, events, criterion, original):
    """Unknown measurement is not persona FAIL and has denominator zero."""
    pilot.require(original['status'] in ('SCORED', 'PERSONA_UNMEASURABLE'),
                  'Only a valid v1 scored/unknown record is eligible')
    checks, persona, reason = {}, None, original.get('reason')
    if original['status'] == 'PERSONA_UNMEASURABLE':
        reason = 'V1 measurement unmeasurable: ' + str(reason or 'No usable work feature')
    else:
        try:
            for alpha in pilot.ALPHAS:
                check = optional_pause_fraction(trace, events, alpha)
                check.update(criterion['intervals'][str(alpha)])
                check['passed'] = pilot.judge(check['value'], check)
                checks[str(alpha)] = check
            persona = checks['0.1']['passed']
            reason = None
        except ValueError as exc:
            checks, reason = {}, str(exc)
    return dict(status='SCORED' if persona is not None else 'PERSONA_UNMEASURABLE',
                reason=reason, checks=checks, persona_constraints_pass=persona,
                joint_task_persona_success=bool(original['task_success'] and persona)
                    if persona is not None else None,
                measured_persona_executions=int(persona is not None))


def freeze(cohort, out):
    cohort, out = Path(cohort).resolve(), Path(out).resolve()
    pilot.require(not out.exists(), 'Fresh declaration directory required')
    v2_path = cohort.parent / 'pacing_v2/protocol.json'
    v2 = pilot.read(v2_path)
    pilot.require(v2['script'] == pilot.artifact(pilot.ROOT/'scripts/actionsense_persona20_pacing_v2.py'),
                  'Original v2 implementation changed')
    selection = pilot.read(cohort/'selection.json')
    pilot.require([r['clip_id'] for r in selection['cases']] == list(pilot.IDS), 'Wrong original cohort')
    cases = []
    for row in selection['cases']:
        plan_path = Path(row['plan']); plan = pilot.read(plan_path)
        pins = {i['path']: i['sha256'] for i in plan['inputs']}
        items = [pilot.artifact(p) for p in (plan['private_criterion'], plan['public_input'])]
        pilot.require(all(pins.get(i['path']) == i['sha256'] for i in items), 'Source/public input changed')
        old = next(c for c in v2['cases'] if c['clip_id'] == row['clip_id'])
        pilot.require(old['criterion'] == items[0], 'V2 source criterion mismatch')
        cases.append(dict(clip_id=row['clip_id'], plan=pilot.artifact(plan_path),
                          criterion=items[0], public_input=items[1]))
    dependencies = [pilot.artifact(pilot.ROOT/'scripts'/name) for name in
                    ('actionsense_persona20.py', 'actionsense_persona_pilot.py',
                     'actionsense_persona20_pacing_v2.py')]
    declaration = dict(schema='actionsense.persona20.policy_pause_correction/2.1',
        declared_at=datetime.now(timezone.utc).isoformat(), script=pilot.artifact(__file__),
        dependencies=dependencies, original_v2_protocol=pilot.artifact(v2_path),
        original_source_protocol=pilot.artifact(cohort/'protocol.json'),
        original_selection=pilot.artifact(cohort/'selection.json'), cases=cases,
        scope=v2['criterion_scope'], implementation_changes=[
            'Define first/last work from peel_strip events with end_s > start_s; keep failed positive-duration actions and all intervening frames.',
            'Propagate v1 PERSONA_UNMEASURABLE and corrected-window measurement ValueError as null persona/joint with measured_persona_executions=0.'],
        rationale='A zero-duration safe rejection performs no work and must not expand the executed-work window. Missing/degenerate work cannot define relative pacing.',
        prior_outcomes_known='101/103/106 task and physical PASS, v2 persona FAIL were known during code review; this is not an outcome-blind declaration.',
        timing_scope='Source-code/synthetic-regression bugfix declaration before v2.1 recomputation. Retrospective for completed episodes; prospective for later offline scoring.',
        source_bounds_changed=False, smoothing_changed=False, relative_detector_changed=False,
        role_mapping_changed=False, public_profiles_changed=False, task_criteria_changed=False,
        original_v1_v2_results_preserved=True, current_batch_changed=False,
        new_model_calls=0, new_simulations=0)
    out.mkdir(parents=True, exist_ok=False)
    pilot.write(out/'protocol.json', declaration)
    return declaration


def verify_declaration(protocol_path):
    protocol = pilot.read(protocol_path)
    pilot.require(protocol['schema'] == 'actionsense.persona20.policy_pause_correction/2.1', 'Wrong correction schema')
    pilot.require(protocol['script'] == pilot.artifact(__file__), 'Correction implementation changed')
    artifacts = [*protocol['dependencies'], protocol['original_v2_protocol'],
                 protocol['original_source_protocol'], protocol['original_selection']]
    for row in protocol['cases']:
        artifacts.extend(row[k] for k in ('plan', 'criterion', 'public_input'))
    for item in artifacts:
        pilot.require(pilot.sha(item['path']) == item['sha256'], 'Frozen correction input changed: '+item['path'])
    return protocol


def score(plan_path, protocol_path, out):
    plan_path, protocol_path, out = map(lambda p: Path(p).resolve(), (plan_path, protocol_path, out))
    pilot.require(not out.exists(), 'Fresh score directory required; original scores are never overwritten')
    protocol = verify_declaration(protocol_path)
    plan = pilot.read(plan_path); pilot.verify(plan)
    entry = next(r for r in protocol['cases'] if r['clip_id'] == plan['clip_id'])
    pilot.require(entry['plan'] == pilot.artifact(plan_path), 'Foreign plan')
    original_path = plan_path.parent/'persona_result.json'
    original = pilot.read(original_path)
    trial = Path(plan['actual_run']); run = pilot.read(trial/'run.json')
    pilot.require(original['clip_id'] == plan['clip_id'] and original['valid_executions'] == 1,
                  'Foreign/invalid v1 result')
    pilot.require(original['source_run'] == pilot.artifact(trial/'run.json') and
                  run['status'] == 'COMPLETED' and run['valid_executions'] == 1,
                  'Wrong or invalid original episode')
    pilot.require(original['task_success'] == run['task_success'] and
                  original['physical_quality'] == run.get('physical_quality'), 'Original native outcomes changed')
    pilot.require(original['criterion'] == entry['criterion'] and original['plan'] == entry['plan'],
                  'Wrong v1 source/plan binding')
    evidence = [*original['evidence'], original['source_run'], entry['criterion'], entry['public_input'],
                entry['plan'], pilot.artifact(original_path), pilot.artifact(protocol_path),
                protocol['script'], *protocol['dependencies']]
    for item in evidence:
        pilot.require(pilot.sha(item['path']) == item['sha256'], 'Actual evidence changed: '+item['path'])
    ev = trial/'job/evidence'
    pins = {i['path']: i['sha256'] for i in original['evidence']}
    for path in (ev/'trace.json', ev/'execution_events.json'):
        pilot.require(pins.get(str(path)) == pilot.sha(path), 'Raw measurement not bound by v1')
    public = pilot.read(plan['public_input'])
    requests = sorted((trial/'job').glob('spool/*/requests/*.json'))
    pilot.require(len(requests) == original['model_calls'] and 1 <= len(requests) <= 15, 'Actual request count differs')
    for request in requests:
        pilot.require(pins.get(str(request)) == pilot.sha(request), 'Unbound actual request')
        pilot.require(pilot.read(request)['task'].get('profile_memory_context') == public, 'Actual context differs')
    trace, events = pilot.read(ev/'trace.json'), pilot.read(ev/'execution_events.json')
    criterion = pilot.read(plan['private_criterion'])
    computed = evaluate(trace, events, criterion, original)
    zero_events = [i for i, e in enumerate(events) if e.get('action', {}).get('skill') == 'peel_strip'
                   and e['end_s'] == e['start_s']]
    prior_v2_path = plan_path.parent/'persona_result_v2.json'
    comparison = dict(prior_v2_available=prior_v2_path.exists())
    if prior_v2_path.exists():
        prior = pilot.read(prior_v2_path); evidence.append(pilot.artifact(prior_v2_path))
        pilot.require(prior['clip_id'] == plan['clip_id'] and prior['source_run'] == original['source_run']
                      and prior['v1_result'] == pilot.artifact(original_path), 'Foreign original v2 result')
        comparison.update(prior_v2=pilot.artifact(prior_v2_path),
            checks_exactly_unchanged=prior['checks'] == computed['checks'],
            persona_unchanged=prior['persona_constraints_pass'] == computed['persona_constraints_pass'],
            joint_unchanged=prior['joint_task_persona_success'] == computed['joint_task_persona_success'])
    result = dict(schema='actionsense.persona20.policy_pause_result/2.1', scope=protocol['scope'],
        clip_id=plan['clip_id'], user_id=public['binding']['user_id'], **computed,
        task_success=original['task_success'], physical_quality=original['physical_quality'], valid_executions=1,
        model_calls=original['model_calls'], executed_actions=original['executed_actions'],
        actual_request_context_exact=True, source_run=original['source_run'],
        protocol=pilot.artifact(protocol_path), source_criterion=entry['criterion'],
        v1_result=pilot.artifact(original_path), v1_full_pacing_persona_constraints_pass=original['persona_constraints_pass'],
        zero_duration_peel_event_indices=zero_events, comparison=comparison, evidence=evidence,
        new_model_calls_by_scoring=0, new_simulations=0, original_scores_changed=False)
    verify_declaration(protocol_path)
    for item in evidence:
        pilot.require(pilot.sha(item['path']) == item['sha256'], 'Input changed during offline scoring')
    out.mkdir(parents=True, exist_ok=False)
    pilot.write(out/'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    declare = sub.add_parser('freeze'); declare.add_argument('--cohort', type=Path, required=True); declare.add_argument('--out', type=Path, required=True)
    evaluate_parser = sub.add_parser('score')
    for name in ('plan', 'protocol', 'out'):
        evaluate_parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.cohort, args.out) if args.mode == 'freeze' else score(args.plan, args.protocol, args.out)
    print(json.dumps({k: result[k] for k in ('schema', 'clip_id', 'status', 'persona_constraints_pass') if k in result}, indent=2))
