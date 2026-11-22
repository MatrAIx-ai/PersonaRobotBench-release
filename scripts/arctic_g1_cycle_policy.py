"""Explicit model-selected goals for an authored402 cycle, separate from grasp.

This module starts neither physics nor inference. A separately qualified motor
adapter must implement each supplied single-goal interval. No complete cycle or
next action is chosen here, and original source-use/persona remain unvalidated.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path

from persona_robot_bench.external_controller import _validate, atomic_json, ControllerError
from v2d_contact_astra_policy import MODEL, EFFORT
from audit_arctic_inference import _check_no_answer_inputs

VERSION='arctic.full_g1_authored_cycle_goals/1'
IMPLEMENTATION='native_g1_authored_cycle402_goals_v1'
MAX_DECISIONS=10
MAX_ACTIONS=20
MAX_SIM_SECONDS=90.
APPROACH_SECONDS=11.
OPEN_SECONDS=10.5
CLOSE_SECONDS=9.9
DONE_SECONDS=2.
OPEN_GOAL_RAD=1.65
CLOSED_GOAL_RAD=.05
DT=1/240


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def obj(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


def action_schema():
    return dict(anyOf=[obj(dict(skill=dict(type='string',enum=[name])))for name in('approach','open','close','observe','done')]+[
        obj(dict(skill=dict(type='string',enum=['hold']),duration_s=dict(type='number',minimum=.5,maximum=5.)))])


def response_schema():
    return obj(dict(request_id=dict(type='string',minLength=1),model=dict(type='string',enum=[MODEL]),
        reasoning_effort=dict(type='string',enum=[EFFORT]),rationale=dict(type='string'),steps=dict(type='array',minItems=1,maxItems=8,
        items=obj(dict(action=action_schema(),when=obj(dict(last_status=dict(type='string',enum=['any']),object_held=dict(type='null'),object_not_held=dict(type='null'))),
            on_failure=dict(type='string',enum=['replan']))))))


def interval(action,*,approached,commanded_goal_rad):
    """One requested goal only; preserve known mechanical amplitudes/durations."""
    _validate(action,action_schema())
    skill=action['skill']
    if skill=='observe':return dict(kind='observe',duration_s=0.,finished=False)
    if skill=='approach':
        if approached:raise ValueError('Approach was already attempted; no reset or regrasp action is available')
        return dict(kind='approach',duration_s=APPROACH_SECONDS,finished=False)
    if skill in('open','close'):
        if not approached:raise ValueError('A measured approach is required before a hinge goal')
        if not math.isfinite(commanded_goal_rad)or not 0.<=commanded_goal_rad<=OPEN_GOAL_RAD:raise ValueError('Invalid preceding commanded hinge goal')
        return dict(kind='hinge_goal',goal=skill,start_angle_rad=commanded_goal_rad,
            goal_angle_rad=OPEN_GOAL_RAD if skill=='open'else CLOSED_GOAL_RAD,
            duration_s=OPEN_SECONDS if skill=='open'else CLOSE_SECONDS,finished=False)
    duration=DONE_SECONDS if skill=='done'else action['duration_s']
    if type(duration)not in(int,float)or not math.isfinite(duration):raise ValueError('Hold duration must be finite numeric seconds')
    count=round(duration/DT)
    if abs(count*DT-duration)>1e-9:raise ValueError('Duration must match complete240Hz callbacks; no rounding')
    return dict(kind='contact_hold'if approached else'parked_hold',duration_s=duration,
        goal_angle_rad=commanded_goal_rad if approached else None,finished=skill=='done')


def goal_reference(command,elapsed_s):
    """C1 goal trajectory for only the currently authorized interval."""
    if command['kind']not in('hinge_goal','contact_hold'):raise ValueError('No hinge reference for this interval')
    duration=command['duration_s']
    if not math.isfinite(elapsed_s)or not -1e-12<=elapsed_s<=duration+1e-12:raise ValueError('Reference outside authorized interval')
    if command['kind']=='contact_hold':return command['goal_angle_rad'],0.
    u=min(1.,max(0.,elapsed_s/duration));low=command['start_angle_rad'];delta=command['goal_angle_rad']-low
    return low+delta*u*u*(3.-2.*u),delta*6.*u*(1.-u)/duration


def build_task(candidate,frozen_contract,profile,model_contract_sha256):
    source=candidate['source']['source_sample'];contract=frozen_contract['contract']
    identity={k:source[k]for k in('dataset','sample_id','user_id')}
    if candidate['number']!=402 or contract['sample']!=identity or contract['sequence']!=['closed','open','closed']:
        raise ValueError('Only the exact prospectively authored402 cycle is supported')
    if frozen_contract['contract_sha256']!=digest(contract):raise ValueError('Original authored criteria digest differs')
    if not isinstance(model_contract_sha256,str)or len(model_contract_sha256)!=64:raise ValueError('Explicit model contract hash required')
    task=dict(key='v2d_clip402_full_g1_authored_cycle',clip_id=402,source_clip_id=402,task_semantics_version=VERSION,implementation=IMPLEMENTATION,
        instruction='Perform the declared closed, open, closed hinge exercise with the native right hand, choosing each bounded goal from measured state.',
        scope='Authored auxiliary hinge exercise; not the archived original use task, source motion replay, grasp task or source-persona validation.',
        source_identity={k:source[k]for k in('dataset','sample_id','user_id','action')},original_source_action_label=source['action'],
        authored_task_contract=copy.deepcopy(contract),frozen_contract_sha256=frozen_contract['contract_sha256'],model_contract_sha256=model_contract_sha256,
        allowed_skills=['approach','open','hold','close','observe','done'],
        skill_interface=dict(approach='Attempt the fixed selected native surface using only the bounded11s robot approach; measured readiness is reported separately. Does not open or close the object.',
            open='Request only the1.65rad hinge goal over10.5s using measured contact feedback. Does not close afterward.',
            close='Request only the0.05rad hinge goal over9.9s using measured contact feedback. Does not terminate or reopen afterward.',
            hold='Maintain current selected contact goal or parked motor targets for0.5..5s in whole240Hz steps.',
            observe='Read measured state and replan without motor commands or simulated time.',
            done='Hold the current goal or parked targets for2s and end decisions. This does not supply any missing cycle phase or imply success.'),
        operating_bounds=dict(max_hinge_speed_rad_s=1.,max_motor_target_rate_rad_s=2.,invalid_sleep_stale_contacts='stop; no filling or dropped callbacks'),
        budget=dict(max_decisions=MAX_DECISIONS,max_actions=MAX_ACTIONS,max_sim_seconds=MAX_SIM_SECONDS),
        profile_memory_context=copy.deepcopy(profile),source_persona_outcome='NOT_VALIDATED',designed_persona_outcome='N/A',
        acceptance='Only the original raw measured authored-cycle checker decides PASS or FAIL. Completed negative controls and exact motor-interface equivalence are prerequisites to execution.')
    _check_no_answer_inputs(task)
    return task


def public_observation(frame,sensors,*,approached,commanded_goal_rad,validate_state):
    if not callable(validate_state):raise ValueError('Frozen native frame validator required')
    validate_state(frame)
    if frame.get('valid')is not True or frame.get('all_robot_patches_complete')is not True or any(frame['object_sleep_states'].values()):raise ValueError('Unavailable current native measurement')
    oi=sensors['object_bodies'].index(sensors['moving_body']);fi=sensors['filters'].index(sensors['selected_hand_body'])
    raw=frame['raw_normal'];lookup=dict(zip(raw['occupied_indices'],raw['force_N']));start=raw['pair_start_indices'][oi][fi];count=raw['pair_counts'][oi][fi]
    force=sum(abs(float(lookup[i][0]))for i in range(start,start+count))
    value=dict(time_s=frame['t'],measured_frame_sha256=digest(frame),callback_index=frame['callback_index'],
        clip_id=402,implementation=IMPLEMENTATION,measured_hinge_angle_rad=frame['q_rad'],measured_hinge_speed_rad_s=frame['qdot_rad_s'],
        selected_contact=dict(body_pair=[sensors['moving_body'],sensors['selected_hand_body']],normal_force_N=force,valid=True),
        object_bodies=copy.deepcopy(frame['object_bodies']),robot=dict(joint_names=frame['joint_names'],joint_positions_rad=frame['joint_positions_rad'],commanded_targets_rad=frame['joint_targets_rad']),
        controller_state=dict(approach_attempted=approached,commanded_goal_angle_rad=commanded_goal_rad,
            measured_goal_ready=bool(approached and abs(frame['q_rad']-commanded_goal_rad)<=.02 and abs(frame['qdot_rad_s'])<=.1 and force>=.5)),
        source_use_outcome='NOT_VALIDATED',source_persona_outcome='NOT_VALIDATED')
    _check_no_answer_inputs(value);return value


class CycleEnvironment:
    """Inject a qualified single-goal motor adapter; never execute implicit phases."""
    def __init__(self,controller,read_state,sensors,events_path):
        if not callable(read_state)or not callable(getattr(controller,'validate_state',None)):raise ValueError('Actual native readback and frozen validator required')
        self.controller,self.read_state,self.sensors=controller,read_state,sensors
        self.events_path=Path(events_path);self.approached=False;self.commanded_goal_rad=0.;self.actions=0;self.finished=False
        self.start=float(self._state()['t'])

    def _state(self):
        row=self.read_state();self.controller.validate_state(row);return row

    def observe(self):
        return public_observation(self.read_state(),self.sensors,approached=self.approached,commanded_goal_rad=self.commanded_goal_rad,validate_state=self.controller.validate_state)

    def execute(self,action):
        if self.finished:return dict(status='failed',finished=True,reason='already_finished')
        if self.actions>=MAX_ACTIONS:return dict(status='failed',finished=False,reason='action_budget_exhausted')
        self.actions+=1
        try:command=interval(action,approached=self.approached,commanded_goal_rad=self.commanded_goal_rad)
        except(ValueError,ControllerError)as error:return dict(status='failed',finished=False,reason='invalid_goal',detail=str(error))
        if command['kind']=='observe':return dict(status='success',finished=False)
        before=self._state()['t']
        if before-self.start+command['duration_s']>MAX_SIM_SECONDS+1e-9:return dict(status='failed',finished=False,reason='simulation_budget_exhausted')
        # Runtime/integrity failures propagate. They are not task failures or retry signals.
        result=self.controller.execute_goal(copy.deepcopy(command))
        after=self._state()['t']
        if abs(after-before-command['duration_s'])>2e-5:raise ValueError('Native motor interval omitted or added measured callbacks')
        if result.get('status')not in('success','failed'):raise ValueError('Motor adapter must return measured interval status')
        if command['kind']=='approach':self.approached=True # Completed attempt; measured readiness remains in result.
        if command['kind']=='hinge_goal':self.commanded_goal_rad=command['goal_angle_rad']
        self.finished=command['finished']
        return {**result,'finished':self.finished,'authorized_interval':command}

    def record(self,events):atomic_json(self.events_path,events)
