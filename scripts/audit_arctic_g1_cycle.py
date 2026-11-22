"""Verify cycle broker receipts and every motor target against model-only goals."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import numpy as np

import arctic_g1_cycle_policy as policy
from arctic_g1_cycle_job import load_job, artifact, read
from arctic_g1_cycle_loader import compiled, verify_execution_receipts
from arctic_g1_cycle_motor import GoalMotorController
from audit_arctic_inference import (_load, _inventory, _same, _check_no_answer_inputs,
    expected_v1_prompt, bound_inference_schema, matches_request_schema)
from audit_autonomous_astra import require, check_authorized_events
from v2d_contact_astra_policy import validate_response


def check_events(decisions, events, requests, task):
    require(isinstance(events, list) and bool(events), 'No executed model action evidence')
    plans = {d['request_id']: d['actions'] for d in decisions}
    order = {d['request_id']: i for i,d in enumerate(decisions)}
    offsets = {key: 0 for key in plans}
    for i,event in enumerate(events):
        identity=event.get('request_id');result=event.get('result')
        require(type(event.get('index')) is int and event['index']==i and identity in plans, 'Unbound model action index')
        require(all(type(event.get(k)) in (int,float) and math.isfinite(event[k]) for k in ('start_s','end_s')) and event['end_s']>=event['start_s']>=0., 'Invalid measured action times')
        require(event['start_s']>=requests[identity][1]['observation']['time_s']-1e-6, 'Action predates its observation')
        require(isinstance(result,dict) and result.get('status') in ('success','failed') and type(result.get('finished')) is bool, 'Missing model action result')
        require(not result['finished'] or event['action']['skill']=='done', 'Nonterminal action ended episode')
        # A budget-rejected done is not completed. The exact motor/environment
        # replay below must reproduce its zero-time failure and terminal flag.
        if event['action']['skill']=='done' and event['end_s']>event['start_s']:
            require(result['finished'], 'Executed done omitted termination')
        k=offsets[identity]
        require(k<len(plans[identity]) and event['action']==plans[identity][k], 'Action differs from model plan prefix')
        offsets[identity]+=1
    check_authorized_events(decisions,events)
    require({e['request_id']for e in events}==set(plans), 'Inference without an attempted action')
    first=requests[decisions[0]['request_id']][1]['observation']['time_s'];budget=task['budget']
    require(len(events)<=budget['max_actions'] and events[-1]['end_s']-first<=budget['max_sim_seconds']+1e-6, 'Model action/time budget exceeded')
    for decision in decisions:
        identity=decision['request_id'];prior=[e for e in events if order[e['request_id']]<order[identity]]
        observation=requests[identity][1]['observation']
        require(observation.get('execution_history')==prior[-12:], 'Public history differs from actual actions')
        require(not prior or observation['time_s']>=prior[-1]['end_s']-1e-6, 'Replan predates prior action')
        own=[e for e in events if e['request_id']==identity];last=own[-1]
        if len(own)<len(decision['actions']) and last['result']['status']=='success' and last['action']['skill']!='observe' and not last['result']['finished']:
            require(last is events[-1] and (len(events)>=budget['max_actions'] or last['end_s']-first>=budget['max_sim_seconds']-1e-6), 'Successful plan remainder discarded')


def replay_targets(frames, events, contract, candidate, worker, episode):
    """CPU-only replay against every retained actual input; no simulated frames."""
    from arctic_g1_kinematics import NativeKinematics
    config=read(contract['numeric_helpers']['config']['path'])
    helpers=compiled(contract['numeric_helpers']['adapter'], '_cycle_replay_helpers')
    require(len(frames)>=240 and [r['callback_index']for r in frames]==list(range(1,len(frames)+1)), 'Missing actual native callbacks')
    cursor=0
    class Robot:
        dof_names=frames[0]['joint_names']
        def set_joint_position_targets(self,values):
            require(cursor<len(frames), 'Motor command beyond recorded native horizon')
            values=np.asarray(values)
            require(values.shape==(1,len(self.dof_names)) and values[0].astype(float).tolist()==frames[cursor]['joint_targets_rad'], 'Motor target was not authorized by measured single-goal policy')
        def get_joint_positions(self):return np.asarray([frames[max(0,cursor-1)]['joint_positions_rad']])
        def get_joint_velocities(self):return np.zeros((1,len(self.dof_names)))
    def advance():
        nonlocal cursor
        cursor+=1
    carrier=worker.motor.RampedController(Robot(),advance,candidate)
    states=[]
    with tempfile.TemporaryDirectory(prefix='arctic-cycle-motor-audit-') as temporary:
        ledger=Path(temporary)/'ledger.jsonl'
        controller=GoalMotorController(carrier,lambda:frames[cursor-1],config,helpers,NativeKinematics,worker.base.validate_action,ledger)
        try:
            controller.initial_settle()
            env=policy.CycleEnvironment(controller,lambda:frames[cursor-1],contract['physics_binding']['sensors'],Path(temporary)/'events.json')
            states.append(dict(approached=env.approached,commanded_goal_rad=env.commanded_goal_rad,callback=cursor))
            for event in events:
                require(abs(event['start_s']-frames[cursor-1]['t'])<=1e-9, 'Action begins after hidden physical motion')
                actual=env.execute(event['action'])
                require(actual==event['result'] and abs(event['end_s']-frames[cursor-1]['t'])<=1e-9, 'Measured action status/duration differs from exact goal replay')
                states.append(dict(approached=env.approached,commanded_goal_rad=env.commanded_goal_rad,callback=cursor))
        finally:controller.close()
        require(cursor==len(frames), 'Hidden motor callbacks after the final model action')
        recorded=(Path(episode)/'goal_motor_ledger.jsonl').read_bytes()
        require(ledger.read_bytes()==recorded, 'Motor decision ledger differs from exact per-callback recomputation')
    return states,helpers,config


def check_measured_observation(value, by_hash, sensors, state, helpers, config):
    observation=dict(value);observation.pop('execution_history',None)
    frame=by_hash.get(observation.get('measured_frame_sha256'))
    require(frame is not None and frame['callback_index']==state['callback'], 'Model observation is not the latest measured native callback')
    def validate(row):
        helpers.validate_frame(row,callback=state['callback'],dt=config['dt_s'],object_bodies=config['object_bodies'],filter_count=config['filter_count'])
    expected=policy.public_observation(frame,sensors,approached=state['approached'],commanded_goal_rad=state['commanded_goal_rad'],validate_state=validate)
    require(observation==expected, 'Model observation differs from actual measured state/controller history')
    _check_no_answer_inputs(observation)


def audit(job, episode):
    job,episode=Path(job).resolve(strict=True),Path(episode).resolve(strict=True)
    contract,candidate,frozen,task,worker=load_job(job);base=worker.base
    origin_evidence=verify_execution_receipts(job,contract)
    events=_load(episode/'autonomous_events.json')
    requests=_inventory((job/'spool').glob('*/requests/*.json'),'cycle request')
    invocations=_inventory((job/'inference').glob('*/invocation.json'),'cycle invocation')
    require(requests and set(requests)==set(invocations),'Missing, rejected or extra inference requests')
    records=sorted(requests.values(),key=lambda pair:pair[0].name)
    attempts={r['attempt_id']for _,r in records}
    require(len(attempts)==1 and len(records)<=policy.MAX_DECISIONS,'Multiple attempts or excess decisions')
    attempt=next(iter(attempts));decisions,evidence=[],[]
    require(isinstance(attempt,str)and re.fullmatch(r'v2d-autonomous-[0-9a-f]{32}',attempt),'Wrong planner attempt identity')
    frames=list(worker.iter_trace(episode/'trace.jsonl.gz'))
    states,helpers,config=replay_targets(frames,events,contract,candidate,worker,episode)
    by_hash={policy.digest(frame):frame for frame in frames}
    order={request['request_id']:i for i,(_,request) in enumerate(records)}
    for index, (request_path, request) in enumerate(records):
        identity = f"{attempt}-{index:03d}"
        require(request.get("request_id") == identity and request_path.name == f"{index:03d}.json"
                       and request_path.parent.parent.name == attempt, "Request sequence differs")
        require(_same(request.get("task"), task) and matches_request_schema(request.get("response_schema"), policy.response_schema(), identity), "Full-G1 public task/schema differs from the frozen contract")
        require(request.get("expected_model") == policy.MODEL and request.get("expected_reasoning_effort") == policy.EFFORT, "Request changed model/effort")
        prior=[e for e in events if order[e['request_id']]<index]
        check_measured_observation(request["observation"], by_hash, contract['physics_binding']['sensors'], states[len(prior)], helpers, config)
        _check_no_answer_inputs(task)
        response_path = request_path.parent.parent / "responses" / request_path.name
        receipt_path = response_path.with_suffix(".receipt.json")
        require(not response_path.with_suffix(".broker-error.json").exists(), "Accepted inference has an unresolved broker error")
        response, receipt = _load(response_path), _load(receipt_path)
        validate_response(response, receipt, request, request_path.read_bytes(), response_path.read_bytes())
        invocation_path, invocation = invocations[identity]
        folder, inference = invocation_path.parent, (job / "inference").resolve()
        require(folder.name == hashlib.sha256(identity.encode()).hexdigest()[:16] and _same(invocation, receipt), "Broker invocation/receipt identity differs")
        require(invocation.get("broker_policy_version") == "v1" and invocation.get("hint_provenance") is None
                       and invocation.get("exact_duplicate_aliases") == {} and invocation.get("hint_status", {}).get("status") == "disabled",
                       "Broker prompt policy/hints differ from the approved route")
        if invocation.get("backend", "codex") == "codex":
            command = invocation.get("command", [])
            expected = ["exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check", "-C", str(inference),
                        "-m", policy.MODEL, "-c", f'model_reasoning_effort="{policy.EFFORT}"', "-s", "read-only", "--json", "-o", str((folder / "response.json").resolve()), "-"]
            require(len(command) == 17 and Path(command[0]).name == "codex" and command[1:] == expected, "Actual invocation is not the exact existing read-only Medium CLI route")
        start, finish = invocation.get("started_unix"), invocation.get("finished_unix")
        require(type(start) in (int, float) and type(finish) in (int, float)
                       and request["created_at"] <= start <= finish <= request["expires_at"], "Inference lifetime differs")
        require(Path(invocation.get("remote_request", "")).resolve() == request_path.resolve(), "Invocation points to another request")
        for a, b in ((folder / "request.json", request_path), (folder / "response.json", response_path)):
            require(base.digest(a) == base.digest(b), "Broker request/response bytes differ")
        require(_same(_load(folder / "schema.json"), bound_inference_schema(request)), "Actual broker schema differs")
        prompt = folder / "prompt.txt"
        require(base.digest(prompt) == invocation.get("prompt_sha256") and prompt.read_text() == expected_v1_prompt(request), "Actual model prompt differs")
        require(_same(_load(folder / "hint.json"), {"hint": None, "status": "disabled"}), "Hints were injected")
        if invocation.get("backend", "codex") == "api":
            from astra_provider import audit_provider_evidence
            provider_files = audit_provider_evidence(folder, invocation, request,
                request_path.read_bytes(), response_path.read_bytes())
        else:
            require((folder / "stderr.log").is_file(), "Missing original model stderr log")
            wire_path = folder / "events.jsonl"
            wire = [json.loads(line) for line in wire_path.read_text().splitlines() if line.strip()]
            require(wire and all(isinstance(e, dict) and isinstance(e.get("type"), str) for e in wire), "Malformed model wire events")
            require(not any(e["type"] in ("turn.failed", "error") for e in wire) and
                           sum(e.get("type") == "turn.completed" for e in wire) == 1 and wire[-1]["type"] == "turn.completed", "Model invocation did not complete exactly once")
            messages = []
            for event in wire:
                item = event.get("item")
                if isinstance(item, dict):
                    require(item.get("type") in ("reasoning", "agent_message"), "Model used an undeclared tool/side channel")
                    if event.get("type") == "item.completed" and item.get("type") == "agent_message": messages.append(item["text"])
            require(messages and _same(json.loads(messages[-1]), response), "Model message differs from saved output")
            provider_files = [wire_path]
        decisions.append({"request_id": identity, "time_s": request["observation"]["time_s"],
            "actions": [step["action"] for step in response["steps"]], "request_sha256": base.digest(request_path), "response_sha256": base.digest(response_path)})
        evidence.extend(base.artifact(p) for p in (request_path, response_path, receipt_path, invocation_path, prompt, *provider_files))
    check_events(decisions,events,requests,task)
    initialization=read(episode/'object_initialization.json')
    require(initialization['status']=='PASS_DECLARED_RESET' and initialization['authored']==contract['physics_binding']['reset_state'], 'Original reset differs')
    require(all(initialization.get(key)==0 for key in ('object_root_pose_writes_after_boundary','object_force_writes','object_motor_target_writes_after_boundary')), 'Object commands followed declared reset')
    penetration=0.
    for row in frames[:240]:
        raw=row['raw_normal'];lookup=dict(zip(raw['occupied_indices'],raw['separations_m']))
        for counts,starts in zip(raw['pair_counts'],raw['pair_start_indices']):
            for count,start in zip(counts[:len(contract['physics_binding']['sensors']['robot_bodies'])],starts):
                for occupied in range(start,start+count):penetration=max(penetration,-float(lookup[occupied][0]))
    require(penetration<=contract['physics_binding']['initial_penetration_limit_m'], 'Original initial contact penetration criterion failed')
    telemetry=dict(schema_version=worker.cycle.TRACE_SCHEMA,sample=frozen['contract']['sample'],contract_sha256=frozen['contract_sha256'],control=dict(worker.CONTROL),
        provenance=dict(kind='robot_execution',producer='arctic.full_g1_authored_cycle_model/1',run_id=str(episode),clock='measured'),
        frames=[worker.export_frame(row,contract['physics_binding']['sensors'],frozen['contract'])for row in frames])
    score=worker.cycle.score_cycle(frozen,telemetry)
    require(score==read(episode/'authored_cycle_score.json'), 'Original raw cycle score differs')
    if (episode/'verification.json').exists():
        report=read(episode/'verification.json')
        require(report['status']=='MODEL_AUTHORED_CYCLE_RECORDED_AWAITING_AUDIT' and report['valid_executions']==0
            and report['physical_execution_completed']is True and report['inference_action_audit']=='PENDING_POST_SHUTDOWN_CPU_AUDIT'
            and report['contract']==artifact(job/'contract.json'), 'No complete unqualified native model recording')
        require(report['model_calls']==len(decisions) and report['authored_cycle_outcome']==score['authored_cycle_outcome'] and report['trace']==artifact(episode/'trace.jsonl.gz'), 'Worker outcome/model count/trace differs from evidence')
        require(report['source_use_outcome']=='NOT_VALIDATED' and report['source_persona_outcome']=='NOT_VALIDATED' and report['source_motion_replayed']is False, 'Source-use/persona scope changed')
    return dict(status='PASS_AUTHORED402_MODEL_INFERENCE_AND_MOTOR_PROVENANCE',number=402,implementation=policy.IMPLEMENTATION,
        model=policy.MODEL,reasoning_effort=policy.EFFORT,model_calls=len(decisions),executed_actions=len(events),
        task_key=task['key'],contract=artifact(job/'contract.json'),trace=artifact(episode/'trace.jsonl.gz'),
        frames=len(frames),simulation_time_s=frames[-1]['t'],initial_penetration_max_m=penetration,
        all_recorded_motor_targets_exactly_authorized=True,raw_inputs_complete_and_valid=True,
        raw_score=score,authored_cycle_outcome=score['authored_cycle_outcome'],evidence=evidence,
        executed_module_origins=origin_evidence,
        physical_scope='Unchanged setup criterion, native motor bounds/rates, measured hinge operating bounds and complete configured object/robot/table contact buffers. Robot-table and self-contact pairs are not instrumented.',
        source_use_outcome='NOT_VALIDATED',source_persona_outcome='NOT_VALIDATED',new_simulations=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True);parser.add_argument('--episode',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=audit(args.job,args.episode)
    with args.out.open('x')as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({k:result[k]for k in ('status','model_calls','executed_actions','authored_cycle_outcome')}))


if __name__=='__main__':main()
