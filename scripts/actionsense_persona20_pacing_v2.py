#!/usr/bin/env python3
"""Explicit policy-adjustable pause proxy, versioned before cohort outcomes.

The frozen v1 full-tool-pacing score is retained as a diagnostic. This mapping
counts only measured low-motion intervals during optional hold/observe actions
inside the same complete work window. Fixed primitive settle/retract time is
excluded from the numerator, not erased from the trajectory or denominator.
Source support envelopes and all task/physical checkers remain unchanged.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import actionsense_persona20 as pilot


def optional_pause_fraction(trace,events,alpha=.1):
    t,xyz,window=pilot.measured_work(trace,events)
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


def freeze(cohort):
    cohort=Path(cohort).resolve();out=cohort.parent/'pacing_v2';out.mkdir(exist_ok=False)
    diagnostic=pilot.read(cohort.parent/'native_pacing_diagnostic.json')
    first=pilot.read(cohort/'clip101/plan.json');actual=Path(first['actual_run'])
    pilot.require(not(actual/'run.json').exists(),'Freeze before first terminal outcome; otherwise retain as retrospective')
    old=pilot.read(cohort/'selection.json');bounds=[]
    for row in old['cases']:
        c=pilot.read(Path(row['plan']).parent/'criterion.private.json')
        baseline=next(d for d in diagnostic if d['anchor']==(121 if row['semantic_action']=='Peel a cucumber' else 123))
        work=baseline['feature']['window_end_s']-baseline['feature']['window_start_s']
        interval=c['intervals']['0.1'];target=(interval['minimum']+interval['maximum'])/2
        extra=work*target/(1-target)
        # Algebraic budget feasibility only, not a manufactured simulated trace
        # or certificate of motor tracking after an inserted hold.
        pilot.require(extra+work+baseline['feature']['window_start_s']<300,'No original-budget timing solution')
        bounds.append(dict(clip_id=row['clip_id'],criterion=pilot.artifact(Path(row['plan']).parent/'criterion.private.json'),
          source_interval_unchanged=interval,engineering_work_duration_s=work,
          illustrative_optional_hold_s=extra,within_sim_budget=True,
          witness_scope='Timing-only policy-space feasibility, no synthetic execution or successful trial claimed.'))
    protocol=dict(schema='actionsense.persona20.policy_pause_proxy/2',frozen_at=datetime.now(timezone.utc).isoformat(),
      script=pilot.artifact(__file__),criterion_scope='EXPLORATORY_UNCALIBRATED_CROSS_MODAL_PAUSE_PROXY',
      reason='Independent existing engineering controls have full-tool low-motion fractions above every source envelope, exposing mandatory primitive pacing as a confound before new model outcomes.',
      control_diagnostic=pilot.artifact(cohort.parent/'native_pacing_diagnostic.json'),
      first_terminal_outcome_exists=False,first_requests_already_issued=len(list((actual/'job').glob('spool/*/requests/*.json'))),
      new_model_action_values_read_for_rule=False,source_bounds_changed=False,public_profiles_changed=False,
      source_feature='Unchanged whole human crop right-hand low-motion fraction at10% of own p95 speed.',
      robot_feature='Low-motion samples during optional hold/observe phases only, divided by every sample in the unchanged first-to-last-peel work window.',
      excluded_from_numerator='Native primitive align/contact/retract/settling; still included in denominator and v1 diagnostic.',
      limitations=['Human spontaneous pauses and explicit robot hold/observe are an approximate role mapping, not calibrated equivalent detectors.',
        'A criterion PASS is not proof of stable user preference, whole-body imitation or causal personalization.',
        'First101 request began under the identical source profile before this mapping freeze; no terminal outcome/action values used, and both v1/v2 are retained.',
        'Timing witnesses are analytical feasibility, not a measured positive control for the persona criterion.'],
      cases=bounds)
    pilot.write(out/'protocol.json',protocol);return dict(status='POLICY_PAUSE_PROXY_FROZEN',out=str(out),count=len(bounds))


def score(plan_path):
    plan_path=Path(plan_path);plan=pilot.read(plan_path);pilot.verify(plan)
    protocol_path=plan_path.parent.parent.parent/'pacing_v2/protocol.json';protocol=pilot.read(protocol_path)
    pilot.require(protocol['script']==pilot.artifact(__file__),'Frozen v2 scorer changed')
    entry=next(c for c in protocol['cases'] if c['clip_id']==plan['clip_id'])
    pilot.require(entry['criterion']==pilot.artifact(plan['private_criterion']),'Source bounds changed')
    original=pilot.read(plan_path.parent/'persona_result.json')
    for item in original['evidence']:pilot.require(pilot.sha(item['path'])==item['sha256'],'Actual evidence changed')
    ev=Path(plan['actual_run'])/'job/evidence';trace=pilot.read(ev/'trace.json');events=pilot.read(ev/'execution_events.json')
    c=pilot.read(plan['private_criterion']);checks={}
    for alpha in (.05,.1,.2):
        check=optional_pause_fraction(trace,events,alpha);check.update(c['intervals'][str(alpha)])
        check['passed']=pilot.judge(check['value'],check);checks[str(alpha)]=check
    persona=checks['0.1']['passed']
    result=dict(schema='actionsense.persona20.policy_pause_result/2',scope=protocol['criterion_scope'],clip_id=plan['clip_id'],
      task_success=original['task_success'],persona_constraints_pass=persona,joint_task_persona_success=bool(original['task_success'] and persona),
      physical_quality=original['physical_quality'],status='SCORED',valid_executions=1,measured_persona_executions=1,
      model_calls=original['model_calls'],executed_actions=original['executed_actions'],actual_request_context_exact=original['actual_request_context_exact'],
      checks=checks,protocol=pilot.artifact(protocol_path),source_criterion=entry['criterion'],v1_result=pilot.artifact(plan_path.parent/'persona_result.json'),
      v1_full_pacing_persona_constraints_pass=original['persona_constraints_pass'],source_run=original['source_run'],
      new_model_calls_by_scoring=0,new_simulations=0,original_scores_changed=False)
    pilot.write(plan_path.parent/'persona_result_v2.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['freeze','score']);p.add_argument('--cohort',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    print(json.dumps(freeze(a.cohort) if a.mode=='freeze' else score(a.plan),indent=2))
