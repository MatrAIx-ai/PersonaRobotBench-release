#!/usr/bin/env python3
"""CPU-only proposal for one declared auxiliary pause control, never an actor run.

The frozen source envelope selects a midpoint analytically. Only the qualified
engineering reference supplies execution timing; new actor outcomes are not read.
This module has no simulator, model, subprocess, or execution entrypoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = Path('/home/haichao/code/PersonaRobotBench-food121-astra-validation-20261113/reports/v2d_native_food_repair_20261113/native_food121_qualification.json')
QUALIFICATION_SHA = '2dc20666a0cc14ce855b6f9e39448b86c11df5a3c2fe54bcd7271da659511d42'
CRITERION = ROOT/'reports/v2d_persona20_20261114/actionsense/frozen02/clip121/criterion.private.json'
CRITERION_SHA = '1b1fe46d308bf29f3406513056c07371df095f292252f98fa1fea38212bc1c0f'
PROTOCOL = ROOT/'reports/v2d_persona20_20261114/actionsense/pacing_v21/protocol.json'
PROTOCOL_SHA = '242519b46572e22b2089d9a5e7b9d48467f130736f3b6e7b8dcaa134114cb33a'
DT = 1/480


def require(value, message):
    if not value:
        raise ValueError(message)


def artifact(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def read_checked(path, digest):
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, 'Frozen input changed: '+str(path))
    return json.loads(data)


def derive_pause(work_s, interval, *, hold_max_s=5., dt=DT):
    low, high = interval['minimum'], interval['maximum']
    require(all(math.isfinite(x) for x in (work_s, low, high, hold_max_s, dt))
            and work_s > 0 and 0 < low < high < 1 and hold_max_s > 0 and dt > 0,
            'Require measurable reference work and a nontrivial frozen interval')
    fraction = (low+high)/2
    requested = work_s*fraction/(1-fraction)
    count = math.ceil(requested/hold_max_s)
    ticks = math.ceil(requested/(count*dt))
    duration = ticks*dt
    require(.1 <= duration <= hold_max_s, 'Split hold must satisfy original public action bounds')
    total = count*duration
    return dict(frozen_interval=interval, design_fraction=fraction,
                unrounded_pause_s=requested, hold_count=count,
                hold_duration_s=duration, pause_s=total,
                ideal_stationary_fraction=total/(work_s+total),
                formula='H = T * ((lower+upper)/2) / (1-(lower+upper)/2); equal holds rounded upward to native ticks',
                measured_persona_success=None)


def reference_window(paths, events):
    targets = [f'peel_strip_{i:02d}' for i in range(16)]
    require([e['action'] for e in events] == targets and
            all(e['result']['status'] == 'success' for e in events),
            'Original sixteen complete ordered reference actions required')
    require(len(paths) == 98 and paths[0]['phase'] == 'hold' and
            paths[0]['executed_duration_s'] == 3. and paths[-1]['phase'] == 'completion_window',
            'Unexpected original reference primitive structure')
    for i, target in enumerate(targets):
        expected = ['peel_retract', 'peel_align_'+target, 'peel_contact_'+target,
                    'peel_retract_lift', 'peel_retract_outside', 'peel_retract']
        require([p['phase'] for p in paths[1+6*i:7+6*i]] == expected,
                'Unexpected reference primitive sequence')
    work = paths[1:-1]
    for a, b in zip(paths, paths[1:]):
        require(math.isclose(a['start_time_s']+a['executed_duration_s'], b['start_time_s'],
                             abs_tol=1e-6, rel_tol=0), 'Reference primitive clock is discontinuous')
    return dict(start_s=work[0]['start_time_s'],
                end_s=work[-1]['start_time_s']+work[-1]['executed_duration_s'],
                duration_s=sum(p['executed_duration_s'] for p in work),
                insert_after_target=targets[7],
                original_insert_time_s=paths[48]['start_time_s']+paths[48]['executed_duration_s'],
                source='Original measured native path clocks, not nominal fixture costs or actor traces')


def prepare(out):
    out = Path(out).resolve()
    require(not out.exists(), 'Fresh proposal output required')
    qualification = read_checked(QUALIFICATION, QUALIFICATION_SHA)
    criterion = read_checked(CRITERION, CRITERION_SHA)
    protocol = read_checked(PROTOCOL, PROTOCOL_SHA)
    require(qualification['clip_id'] == criterion['clip_id'] == 121
            and criterion['binding']['query_id'] == 'S02_split2_label002'
            and criterion['binding']['user_id'] == 'S02', 'Exact qualified source121 required')
    inputs = [artifact(p) for p in (QUALIFICATION, CRITERION, PROTOCOL, Path(__file__))]
    inputs += [protocol['script'], *protocol['dependencies']]
    case = next(r for r in protocol['cases'] if r['clip_id'] == 121)
    require(Path(case['criterion']['path']).resolve() == CRITERION.resolve()
            and case['criterion']['sha256'] == artifact(CRITERION)['sha256'], 'v2.1 criterion differs')
    inputs.append(case['public_input'])
    producer = qualification['producer']
    require(producer['commit'] == '5a712c0e91bf648f4fb17105c5c14235ca22d1e6', 'Wrong qualified producer')
    for key in ('files', 'input_files'):
        for name, digest in producer[key].items():
            item = artifact(Path(producer['root'])/name)
            require(item['sha256'] == digest, 'Qualified producer input changed: '+name)
            inputs.append(item)
    positive = next(r for r in qualification['controls'] if r['role'] == 'positive')
    folder = Path(positive['directory'])
    for name, digest in positive['files'].items():
        item = artifact(folder/name)
        require(item['sha256'] == digest, 'Original positive control changed: '+name)
        inputs.append(item)
    evidence = folder/'job/evidence'
    verification = json.loads((evidence/'verification.json').read_text())
    audit = json.loads((folder/'mechanism_audit_v2.json').read_text())
    require(verification['status'] == 'EXECUTED' and verification['task_checker']['outcome'] == 'PASS'
            and audit['status'] == 'PASS' and all(audit['checks'].values()), 'Reference own task/physical gate failed')
    paths = verification['native_g1_control']['paths']
    window = reference_window(paths, json.loads((evidence/'execution_events.json').read_text()))
    pause = derive_pause(window['duration_s'], criterion['intervals']['0.1'])
    actions = [dict(skill='hold', duration_s=2.1, effective_native_duration_s=3.,
                    origin='Unchanged original reference prehold; outside persona work window')]
    for i in range(16):
        actions.append(dict(skill='peel_strip', target=f'peel_strip_{i:02d}', speed_scale=1.,
                            origin='Original qualified reference action unchanged'))
        if i == 7:
            actions += [dict(skill='hold', duration_s=pause['hold_duration_s'],
                             origin='New declared auxiliary engineering pause') for _ in range(pause['hold_count'])]
    require(len(actions) <= 65, 'Original actor action cap exceeded')
    projected = verification['final_sim_seconds']+pause['pause_s']
    require(projected < 300., 'Reference timing plus declared pause exceeds original native episode cap')
    report = dict(schema='actionsense.persona20.auxiliary_pause_control_proposal/1',
        status='CPU_PLAN_FROZEN_NOT_EXECUTED_REQUIRES_REVIEW', declared_at=datetime.now(timezone.utc).isoformat(),
        clip_id=121, user_id='S02', query_id='S02_split2_label002',
        scope='DECLARED_AUXILIARY_ENGINEERING_PERSONA_CONTROLLABILITY_CONTROL',
        producer_root=producer['root'], producer_commit=producer['commit'], original_positive=str(folder),
        frozen_source_criterion=artifact(CRITERION), frozen_v21_protocol=artifact(PROTOCOL),
        source_bounds_changed=False, mapping_changed=False, original_reference_changed=False,
        actor_trials_changed=False, actor_outcomes_used_to_compute_hold=False,
        prior_actor_status_known='Six actor episodes were already Task/Physical PASS and DEV persona FAIL when requested; none of their actions/timing are inputs to this plan.',
        reference_work_window=window, pause_design=pause, actions=actions,
        explicit_action_count=len(actions), original_actor_cap=65,
        implicit_completion_window_s=1., projected_final_sim_seconds=projected,
        simulation_cap_s=300., proposed_active_cap_s=900., runtime=qualification['runtime'],
        tool_role='Original native left-palm rigid mounted peeler; measured native_tool_position_m, no grasp-acquisition claim.',
        implementation_plan=[
            'One explicit auxiliary wrapper around checked original FoodG1Environment.execute; no native movement/build/checker replacement.',
            'Run original reference mode/A/prehold3/16 ordered strips. After strip07 returns, issue the five declared legal hold actions at the existing retracted command.',
            'Append separate timed auxiliary events around every execute call, including partial failed calls, for unchanged v2.1 window selection; do not rewrite original legacy events.',
            'Preserve all original trace/full-rate/contact outputs. Enforce 300s partial-error termination and one shared-lock 900s active bound.',
            'Score fresh measured task, unchanged mechanism audit and v2.1 persona separately; never label an auxiliary control as an Astra episode.'],
        qualifications=['Hold execution includes original IK tracking and may last longer than requested.',
            'Ideal stationary fraction is algebra only; relative-p95 speed, smoothing, residual motion and future dynamics require measurement.',
            'Primary alpha0.1 and original alpha0.05/0.2 sensitivities remain unchanged; no search or retuning after this control.',
            'The new controlled action sequence is not a recovered human trajectory or evidence of stable identity preference.'],
        task_success=None, persona_constraints_pass=None, physical_quality=None,
        model_calls=0, new_simulations=0, launch_command=None, inputs=inputs)
    for item in inputs:
        require(artifact(item['path'])['sha256'] == item['sha256'], 'Input changed during CPU closure')
    out.mkdir(parents=True, exist_ok=False)
    (out/'plan.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    result = prepare(parser.parse_args().out)
    print(json.dumps({k:result[k] for k in ('status','clip_id','explicit_action_count','projected_final_sim_seconds','pause_design')}))
