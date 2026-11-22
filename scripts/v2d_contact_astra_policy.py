"""Astra supervises authored contact skills using live measured state.

This is a bounded skill-supervision experiment, not learned motor control.
The next skill is constrained by the existing controller's dependency order.
Only the model may authorize it; waiting advances real physics, and stopping
never grants success. No recorded object pose is used to drive the simulator.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.external_controller import _validate, atomic_json
try:
    from .astra_provider import validate_provider_receipt, configured_planner_identity
except ImportError:
    from astra_provider import validate_provider_receipt, configured_planner_identity

try:
    from .v2d_model_config import selected_identity, request_identity
except ImportError:
    from v2d_model_config import selected_identity, request_identity

MODEL, EFFORT = selected_identity()
VERSION = 'authored_contact_supervisor_v1'


class PolicyDone(Exception):
    pass


def stage_key(label):
    reverse = label.startswith('reverse:')
    plain = label.removeprefix('reverse:')
    obj, _, phase = plain.rpartition(':')
    phase = phase or plain
    obj = obj or 'episode'
    if reverse:
        if phase in ('final_rest', 'withdraw', 'storage_withdraw', 'release') or phase.startswith('center_on_head'):
            return obj + ':acquire'
        if phase in ('close', 'descend', 'approach', 'settled_initial'):
            return obj + ':release_or_finish'
    if phase in ('final_rest', 'stabilize_grasp'):
        return 'episode:settle'
    if phase in ('approach', 'descend', 'close') or phase.startswith('align_actual'):
        return obj + ':acquire'
    if phase in ('lower',) or phase.startswith('center_on_head'):
        return obj + ':position'
    if phase in ('release', 'withdraw', 'storage_withdraw'):
        return obj + ':release_or_finish'
    return obj + ':transport'


def response_schema(next_skill):
    def obj(props):
        return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}
    return obj({
        'request_id': {'type': 'string'}, 'model': {'type': 'string', 'enum': [MODEL]},
        'reasoning_effort': {'type': 'string', 'enum': [EFFORT]}, 'rationale': {'type': 'string'},
        'steps': {'type': 'array', 'minItems': 1, 'maxItems': 1, 'items': obj({
            'action': obj({'skill': {'type': 'string', 'enum': [next_skill, 'wait', 'done']}}),
            'when': obj({'last_status': {'type': 'string', 'enum': ['any']},
                         'object_held': {'type': 'null'}, 'object_not_held': {'type': 'null'}}),
            'on_failure': {'type': 'string', 'enum': ['stop']},
        })},
    })


def validate_response(response, receipt, request, request_raw, response_raw):
    model, effort = request_identity(request)
    _validate(response, request['response_schema'])
    for item in (response, receipt):
        if (item.get('request_id') != request['request_id'] or item.get('model') != model
                or item.get('reasoning_effort') != effort):
            raise ValueError('Inference identity/model/effort mismatch')
    validate_provider_receipt(receipt, request, request_raw, response_raw)
    return response['steps'][0]['action']['skill']


class ContactPlanner:
    def __init__(self, spool, spec, timeout=600, max_decisions=24):
        self.spec = spec
        self.attempt_id = f"v2d-clip{spec['number']}-" + uuid.uuid4().hex
        self.folder = Path(spool) / self.attempt_id
        self.timeout, self.max_decisions = timeout, max_decisions
        self.decisions = []
        self.previous_stage = None

    def decide(self, next_skill, phase, frame, measurement, report):
        if len(self.decisions) >= self.max_decisions:
            raise RuntimeError('Astra decision budget exhausted; no motor fallback')
        number = self.spec['number']
        identity = f'{self.attempt_id}-{len(self.decisions):03d}'
        descriptions = {
            'headphone_put_on': 'Put the headphone onto the head, aligned with both ears, supported by the head, then release it.',
            'headphone_take_off': 'Remove the headphone from the head and keep it physically supported by the robot hand.',
            'clear_board': 'Clear the specified objects and modeled residue from the board into the destination region.',
            'retrieve_items': 'Retrieve the specified box from the cabinet and place it on the destination surface.',
            'retrieve_replace_items': 'Return the specified box to its assigned cabinet region and release it on its support.',
        }
        objects = {n: {k: v for k, v in state.items() if k != 'contact_forces_N'}
                   for n, state in frame['objects'].items()}
        request = {
            'protocol_version': 1, 'request_id': identity, 'attempt_id': self.attempt_id,
            'created_at': time.time(), 'expires_at': time.time()+self.timeout,
            'expected_model': MODEL, 'expected_reasoning_effort': EFFORT,
            'task': {
                'key': f'v2d_clip{number}_contact', 'clip_id': number,
                'description': descriptions[self.spec['task_group']],
                'allowed_skills': [next_skill, 'wait', 'done'],
                'skill_interface': {
                    next_skill: 'Execute the next authored joint-control stage until a different stage boundary, then request fresh measured state. Required dependencies are fixed by this controller. No object teleportation or hand attachments.',
                    'wait': 'Hold current joint targets for 0.5 simulated seconds, then observe again; at most two waits at this boundary.',
                    'done': 'Stop additional manipulation, hold existing targets for 1 second, and independently score actual measurements. Does not claim success.',
                },
                'control_scope': VERSION + ': fixed-base, calibrated authored skills; privileged state, no RGB, no persona alternatives. Some motor skills use packaged reference JOINT targets executed through new PhysX; never replay object poses as physics.',
                'goals': self.spec.get('goals', {}), 'regions': self.spec.get('regions', {}),
                'criteria': {k: self.spec['config'][k] for k in ('target_rules', 'task_rules', 'time_window_rules')},
                'budget': {'max_model_decisions': self.max_decisions},
            },
            'observation': {
                'time_s': frame['t'], 'next_controller_phase': phase, 'next_stage': next_skill,
                'objects': objects, 'head': frame.get('head'),
                'robot': {'joint_names': report['joint_names'], 'joint_positions_rad': frame['joint_positions_rad']},
                'measurements': measurement['measurements'],
                'initial_state_ready': report.get('initial_state_ready'), 'initial_issues': report.get('initial_issues'),
                'max_furniture_contact_N': report.get('max_robot_furniture_contact_N'),
                'previous_actions': [{'skill': d['skill'], 'time_s': d['time_s']} for d in self.decisions],
            },
            'response_schema': response_schema(next_skill),
        }
        path = self.folder / 'requests' / f'{len(self.decisions):03d}.json'
        atomic_json(path, request)
        raw = path.read_bytes()
        atomic_json(self.folder/'status.json', {'status': 'waiting', 'request_id': identity})
        response_path = self.folder/'responses'/path.name
        deadline = time.monotonic()+self.timeout
        while time.monotonic() < deadline:
            if response_path.with_suffix('.broker-error.json').exists():
                raise RuntimeError('Astra inference failed; see broker-error.json')
            receipt_path = response_path.with_suffix('.receipt.json')
            if response_path.exists() and receipt_path.exists():
                response_raw = response_path.read_bytes()
                response, receipt = json.loads(response_raw), json.loads(receipt_path.read_text())
                skill = validate_response(response, receipt, request, raw, response_raw)
                self.decisions.append({'request_id': identity, 'time_s': frame['t'], 'phase': phase,
                    'skill': skill, 'rationale': response['rationale'],
                    'request_sha256': hashlib.sha256(raw).hexdigest(),
                    'response_sha256': hashlib.sha256(response_raw).hexdigest()})
                atomic_json(self.folder/'status.json', {'status': 'executing', 'request_id': identity})
                print('ASTRA_DECISION', json.dumps(self.decisions[-1]), flush=True)
                return skill
            time.sleep(.25)
        raise TimeoutError('Astra deadline expired; no scripted fallback')

    def authorize(self, label, observe, hold):
        stage = stage_key(label)
        if stage == self.previous_stage:
            return
        for waits in range(3):
            frame, measurement, report = observe()
            skill = self.decide(stage, label, frame, measurement, report)
            if skill == 'done':
                raise PolicyDone('Astra ended manipulation')
            if skill == stage:
                self.previous_stage = stage
                return
            if waits == 2:
                raise RuntimeError('Astra exceeded boundary wait budget')
            hold(.5, 'astra_wait')

    def close(self, status):
        atomic_json(self.folder/'status.json', {'status': status, 'decisions': len(self.decisions)})
