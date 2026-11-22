"""Receipt-verified Astra replanning over unordered physical skill primitives."""
import hashlib
import copy
import json
from pathlib import Path
import time
import uuid
from persona_robot_bench.external_controller import atomic_json
from v2d_contact_astra_policy import validate_response, MODEL, EFFORT

VERSION = 'v2d_autonomous_skills_v1'


class DecisionBudgetExhausted(RuntimeError):
    """The configured decision count ended normally; no further request was made."""

    def __init__(self, decision_count, max_decisions):
        super().__init__('Astra decision budget exhausted; no scripted fallback')
        self.decision_count = decision_count
        self.max_decisions = max_decisions


def measured_stability(trace, names, window=.5):
    """Object finite differences, matching the independent rest checker convention."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    rows=[f for f in trace if f['t']>=trace[-1]['t']-window-1e-9]
    if len(rows)<2:return {'available':False}
    times=np.array([f['t'] for f in rows]);result={}
    for name in names:
        pos=np.array([f['objects'][name]['position'] for f in rows])
        q=np.array([f['objects'][name]['quaternion_wxyz'] for f in rows])
        rot=Rotation.from_quat(q[:,[1,2,3,0]])
        result[name]={'translation_speed_max_m_s':float(np.max(np.linalg.norm(np.diff(pos,axis=0)/np.diff(times)[:,None],axis=-1))),
                      'angular_speed_max_rad_s':float(np.max((rot[:-1].inv()*rot[1:]).magnitude()/np.diff(times))),
                      'min_hand_contact_N':float(min(f['objects'][name]['hand_contact_N'] for f in rows))}
    return {'available':True,'window_s':float(times[-1]-times[0]),'objects':result}


def obj(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def schema(skills, objects, targets):
    return obj({
        'request_id': {'type': 'string'}, 'model': {'type': 'string', 'enum': [MODEL]},
        'reasoning_effort': {'type': 'string', 'enum': [EFFORT]}, 'rationale': {'type': 'string'},
        'steps': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': obj({
            'action': obj({
                'skill': {'type': 'string', 'enum': skills},
                'object': {'type': 'string', 'enum': objects + ['none']},
                'target': {'type': 'string', 'enum': targets + ['none']},
                'speed_scale': {'type': 'number', 'minimum': .5, 'maximum': 1.5},
                'grip_scale': {'type': 'number', 'minimum': .6, 'maximum': 1.5},
                'duration_s': {'type': 'number', 'minimum': .1, 'maximum': 5.},
            }),
            'when': obj({'last_status': {'type': 'string', 'enum': ['any']},
                         'object_held': {'type': 'null'}, 'object_not_held': {'type': 'null'}}),
            'on_failure': {'type': 'string', 'enum': ['replan']},
        })},
    })


def persona(group, variant):
    if variant not in ('A', 'B'):
        raise ValueError('Unknown explicit persona')
    text = ('After securely acquiring each object for the first time in this episode, pause with it still for at least 2 seconds '
            'before lifting or transporting it. If already held initially, pause before its first movement.'
            if variant == 'A' else
            'Complete manipulation continuously, without an extra deliberate pause between acquiring '
            'an object and lifting or transporting it. Final settling for safety is always allowed.')
    if group == 'clear_board':
        text += (' Move board_item_00 first, then board_item_01.' if variant == 'A' else
                 ' Move board_item_01 first, then board_item_00.')
    return {'id': variant, 'source': 'designed_explicit_preference_not_inferred_identity', 'instruction': text}


class AutonomousPlanner:
    def __init__(self, spool, task, response_schema, timeout=600, max_decisions=20):
        self.attempt_id = 'v2d-autonomous-' + uuid.uuid4().hex
        self.folder = Path(spool) / self.attempt_id
        self.task, self.schema = task, response_schema
        self.timeout, self.max_decisions = timeout, max_decisions
        self.decisions = []

    def decide(self, observation):
        if len(self.decisions) >= self.max_decisions:
            raise DecisionBudgetExhausted(len(self.decisions), self.max_decisions)
        identity = f'{self.attempt_id}-{len(self.decisions):03d}'
        # Give the model the exact literal in the schema as well as the envelope.
        # This strengthens validation; never repair a mismatched raw response.
        request_schema = copy.deepcopy(self.schema)
        request_schema['properties']['request_id']['enum'] = [identity]
        request = dict(protocol_version=1, request_id=identity, attempt_id=self.attempt_id,
                       created_at=time.time(), expires_at=time.time()+self.timeout,
                       expected_model=MODEL, expected_reasoning_effort=EFFORT,
                       task=self.task, observation=observation, response_schema=request_schema)
        path = self.folder / 'requests' / f'{len(self.decisions):03d}.json'
        atomic_json(path, request)
        raw = path.read_bytes()
        atomic_json(self.folder/'status.json', dict(status='waiting', request_id=identity))
        response_path = self.folder/'responses'/path.name
        deadline = time.monotonic()+self.timeout
        while time.monotonic() < deadline:
            if response_path.with_suffix('.broker-error.json').exists():
                raise RuntimeError('Astra inference failed; preserve broker evidence')
            receipt_path = response_path.with_suffix('.receipt.json')
            if response_path.exists() and receipt_path.exists():
                response_raw = response_path.read_bytes()
                response = json.loads(response_raw)
                # This validates the entire supplied schema and immutable invocation/hash identity.
                validate_response(response, json.loads(receipt_path.read_text()), request, raw, response_raw)
                entry = dict(request_id=identity, time_s=observation['time_s'],
                             actions=[s['action'] for s in response['steps']], rationale=response['rationale'],
                             request_sha256=hashlib.sha256(raw).hexdigest(),
                             response_sha256=hashlib.sha256(response_raw).hexdigest())
                self.decisions.append(entry)
                atomic_json(self.folder/'status.json', dict(status='executing', request_id=identity))
                print('ASTRA_AUTONOMOUS_PLAN', json.dumps(entry), flush=True)
                return entry['actions']
            time.sleep(.25)
        raise TimeoutError('Astra deadline expired; no fallback')

    def close(self, status):
        atomic_json(self.folder/'status.json', dict(status=status, decisions=len(self.decisions)))


def run_loop(env, planner, max_actions=80, max_sim_seconds=240, terminal_check=None):
    """Execute returned actions; an optional measured terminal condition may stop.

    The caller must freeze its terminal contract before inference. Reaching that
    condition is recorded separately from a model-issued done action.
    """
    events = []
    start = env.observe()['time_s']
    while len(events) < max_actions:
        observation = env.observe()
        if observation['time_s']-start >= max_sim_seconds:
            return {'status': 'simulation_budget_exhausted', 'events': events}
        if terminal_check is not None:
            terminal = terminal_check()
            if terminal is not None:
                return {'status': 'goal_reached', 'terminal_evidence': terminal, 'events': events}
        observation['execution_history'] = events[-12:]
        try:
            actions = planner.decide(observation)
        except DecisionBudgetExhausted as limit:
            # Like the existing action/time bounds, this ends execution so the
            # caller can score the exact terminal trace. It grants no task PASS,
            # extra action, artificial hold, model-issued done, or extra request.
            return {'status': 'decision_budget_exhausted', 'events': events,
                    'decision_count': limit.decision_count, 'max_decisions': limit.max_decisions}
        for action in actions:
            if len(events) >= max_actions:
                break
            if env.observe()['time_s']-start >= max_sim_seconds:
                return {'status': 'simulation_budget_exhausted', 'events': events}
            before = env.observe()['time_s']
            result = env.execute(action)
            event = dict(index=len(events), request_id=planner.decisions[-1]['request_id'],
                         start_s=before, end_s=env.observe()['time_s'], action=action, result=result)
            events.append(event)
            env.record(events)
            if result.get('finished'):
                return {'status': 'model_finished', 'events': events}
            if terminal_check is not None:
                terminal = terminal_check()
                if terminal is not None:
                    return {'status': 'goal_reached', 'terminal_evidence': terminal, 'events': events}
            if result['status'] != 'success' or action['skill'] == 'observe':
                break
    return {'status': 'action_budget_exhausted', 'events': events}
