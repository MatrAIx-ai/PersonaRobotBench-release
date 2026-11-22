"""Bounded physical regression of saved actions; never a model evaluation."""
import hashlib
import json
from pathlib import Path
import sys
# Direct Isaac script launches start with scripts/ on sys.path. Use the frozen
# job root, as the existing contact-policy adapter does, rather than a host repo.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.external_controller import _validate


def load_actions(path, action_schema):
    raw=Path(path).read_bytes();actions=json.loads(raw)
    _validate(actions,dict(type='array',minItems=1,maxItems=100,items=action_schema),'recorded_control')
    return actions,hashlib.sha256(raw).hexdigest()


def run_actions(env, actions, max_sim_seconds=600):
    events=[];start=env.t
    for action in actions:
        if env.t-start>=max_sim_seconds:
            return dict(status='control_time_budget',events=events,is_model_execution=False)
        before=env.t;result=env.execute(action)
        events.append(dict(index=len(events),request_id=None,start_s=before,end_s=env.t,action=action,result=result))
        env.record(events)
        print('RECORDED_CONTROL',len(events),action['skill'],result['status'],flush=True)
        if result.get('finished') or result['status']!='success':break
    return dict(status='recorded_control_complete',events=events,is_model_execution=False)
