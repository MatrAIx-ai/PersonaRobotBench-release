"""Clip 119 decisions through the team's Codex file broker; no motor fallback."""
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.external_controller import _validate, atomic_json

MODEL = 'gpt-6-astra'
EFFORT = 'medium'


def response_schema():
    def obj(properties):
        return {'type':'object', 'properties':properties, 'required':list(properties), 'additionalProperties':False}
    return obj({'request_id':{'type':'string'}, 'model':{'type':'string','enum':[MODEL]},
                'reasoning_effort':{'type':'string','enum':[EFFORT]}, 'rationale':{'type':'string'},
                'steps':{'type':'array','minItems':1,'maxItems':1,'items':obj({
                    'action':obj({'skill':{'type':'string','enum':['turn_and_regrip','separate_lid','done']},
                                  'cycles':{'anyOf':[{'type':'integer','minimum':1,'maximum':6},{'type':'null'}]}}),
                    'when':obj({'last_status':{'type':'string','enum':['any']},'object_held':{'type':'null'},'object_not_held':{'type':'null'}}),
                    'on_failure':{'type':'string','enum':['stop']}})}})


def validate_decision(response, receipt, request, request_raw, response_raw, boundary):
    _validate(response, request['response_schema'])
    for item in (response, receipt):
        if (item.get('request_id') != request['request_id'] or item.get('model') != MODEL
                or item.get('reasoning_effort') != EFFORT):
            raise ValueError('Inference identity/model/effort mismatch')
    command = receipt.get('command', [])
    if (receipt.get('status') != 'inference_complete'
            or receipt.get('request_sha256') != hashlib.sha256(request_raw).hexdigest()
            or receipt.get('response_sha256') != hashlib.sha256(response_raw).hexdigest()
            or '-m' not in command or command[command.index('-m')+1:command.index('-m')+2] != [MODEL]
            or f'model_reasoning_effort="{EFFORT}"' not in command):
        raise ValueError('Invalid inference receipt')
    action = response['steps'][0]['action']
    allowed = {'ready':['turn_and_regrip','done'], 'cycle_complete':['turn_and_regrip','done'],
               'thread_released':['separate_lid','done'], 'final_hold':['done']}[boundary]
    if action['skill'] not in allowed:
        raise ValueError('Skill incompatible with measured thread/phase state')
    if action['skill'] == 'turn_and_regrip':
        if type(action['cycles']) is not int or not 1 <= action['cycles'] <= 6:
            raise ValueError('A turn batch must contain 1 to 6 cycles')
    elif action['cycles'] is not None:
        raise ValueError('Non-turn skills require cycles=null')
    return action


class JarPlanner:
    def __init__(self, spool, timeout=600, max_decisions=8):
        self.attempt_id = 'v2d-clip119-' + uuid.uuid4().hex
        self.folder = Path(spool)/self.attempt_id
        self.timeout, self.max_decisions = timeout, max_decisions
        self.decisions = []

    def decide(self, boundary, state, joints, measurement, turns, elapsed, cycles):
        if len(self.decisions) >= self.max_decisions:
            raise RuntimeError('Model decision budget exhausted; no scripted fallback')
        identity = f'{self.attempt_id}-{len(self.decisions):03d}'
        request = {'protocol_version':1, 'request_id':identity, 'attempt_id':self.attempt_id,
                   'created_at':time.time(), 'expires_at':time.time()+self.timeout,
                   'expected_model':MODEL, 'expected_reasoning_effort':EFFORT,
                   'task':{'key':'v2d_clip119_open_jar', 'clip_id':119,
                           'description':'Open the jar, separate its lid, and leave the opening clear. No persona alternatives are implemented for this pilot.',
                           'allowed_skills':['turn_and_regrip','separate_lid','done'],
                           'skill_interface':{
                               'turn_and_regrip':'cycles is an integer 1..6. Existing joint-only IK skill turns up to 1.2 radians per cycle, releases the right fingers, withdraws, resets the wrist, approaches and regrips. Left hand holds jar. Progress can slip; inspect fresh measured state. Checks thread release at the end of each 2-second turning segment and skips remaining cycles on release; does not interrupt mid-segment. Available only at ready/cycle_complete.',
                               'separate_lid':'cycles=null. Only after measured thread release: existing joint-only IK skill lifts 0.04m and moves laterally 0.10m then holds for 2s. Next decision is final_hold.',
                               'done':'cycles=null. Ends the episode without claiming success. Independent unchanged checker scores actual measurements.'},
                           'control_scope':'Privileged measured-state planning; fixed base; prealigned objects; calibrated physical finger closure. Compliant screw model; no hand attachments or object pose writes during execution. No RGB, human-motion inference, or persona comparison.',
                           'budget':{'max_turn_cycles':24, 'max_sim_seconds':190, 'max_model_decisions':self.max_decisions}},
                   'observation':{'instruction':'Open the jar and leave its opening clear.',
                                  'boundary':boundary, 'time_s':elapsed, 'objects':state['objects'],
                                  'robot':{'joint_names':joints,'joint_positions_rad':state['joint_positions_rad']},
                                  'measurements':measurement, 'measured_turns':turns, 'completed_regrip_cycles':cycles,
                                  'previous_actions':[d['action'] for d in self.decisions]},
                   'response_schema':response_schema()}
        path = self.folder/'requests'/f'{len(self.decisions):03d}.json'
        atomic_json(path, request)
        raw = path.read_bytes()
        atomic_json(self.folder/'status.json', {'status':'waiting','request_id':identity})
        response_file = self.folder/'responses'/path.name
        receipt_file = response_file.with_suffix('.receipt.json')
        error_file = response_file.with_suffix('.broker-error.json')
        deadline = time.monotonic()+self.timeout
        while time.monotonic() < deadline:
            if error_file.exists():
                raise RuntimeError('Astra broker failed; inspect retained broker-error.json')
            if response_file.exists() and receipt_file.exists():
                response_raw = response_file.read_bytes()
                response, receipt = json.loads(response_raw), json.loads(receipt_file.read_text())
                action = validate_decision(response, receipt, request, raw, response_raw, boundary)
                entry = {'request_id':identity,'simulation_time_s':elapsed,'boundary':boundary,
                         'action':action,'rationale':response['rationale'],
                         'request_sha256':hashlib.sha256(raw).hexdigest(),
                         'response_sha256':hashlib.sha256(response_raw).hexdigest()}
                self.decisions.append(entry)
                atomic_json(self.folder/'status.json', {'status':'executing','request_id':identity})
                print('ASTRA_DECISION', json.dumps(entry), flush=True)
                return action
            time.sleep(.25)
        raise TimeoutError('Astra deadline expired; no scripted fallback')

    def close(self, status):
        atomic_json(self.folder/'status.json', {'status':status})
