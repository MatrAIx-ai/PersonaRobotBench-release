"""infra_core adapter preserving transfer tasks' measured 120 Hz contact history."""
import copy
import json
import math
import re
import numpy as np
from scripts.transfer_task_logic import TransferLogic


class TransferBenchmark:
    def __init__(self, root):
        self.logic = TransferLogic(root)
        self.config = self.logic.config
        self.trace_array = 'native/' + root.name + '/trace_json'
        self.audit_array = 'native/' + root.name + '/audit_json'

    def reference_state(self, persona):
        state = self.logic.reference_state(persona)
        state['_trajectory'] = self.logic.reference_trajectory(persona)
        state['_synthetic_fixture'] = True
        return state

    def initial_robot_state(self, joint_names):
        q = dict.fromkeys(joint_names, 0.)
        for pattern, value in self.logic.read_config('robot.json')['home_joint_positions_rad'].items():
            q.update({n: value for n in joint_names if re.fullmatch(pattern, n)})
        x,y,z = self.config['robot_mount']['position']
        w,_,_,qz = self.config['robot_mount']['orientation_wxyz']
        return {'joint_positions':q, 'base':{'x':x,'y':y,'pelvis_z':z,'yaw':2*math.atan2(qz,w),'pitch':0.}}

    def record_episode_evidence(self, episode, trace, *, synthetic=False):
        audit = None
        if isinstance(trace, dict):
            audit, trace = trace.get('audit'), trace.get('trace', [])
        payload = json.dumps(trace, separators=(',',':'), allow_nan=False).encode('utf-8')
        episode.arrays[self.trace_array] = np.frombuffer(payload,dtype=np.uint8).copy()
        if audit is not None:
            payload = json.dumps(audit, separators=(',',':'), allow_nan=False).encode('utf-8')
            episode.arrays[self.audit_array] = np.frombuffer(payload,dtype=np.uint8).copy()
        episode.meta['native_evidence'] = {'array':self.trace_array, 'sample_hz':1/self.config['physics_dt'],
            'source':'synthetic_evaluator_fixture' if synthetic else 'physx_contact_report_and_measured_object_pose',
            'synthetic_fixture':bool(synthetic)}

    @staticmethod
    def _decode(episode, key):
        data = episode.arrays.get(key)
        if isinstance(data, np.ndarray) and data.ndim == 1 and data.dtype == np.uint8:
            try:
                return json.loads(data.tobytes().decode('utf-8'))
            except (ValueError, UnicodeError):
                pass
        return None

    def evaluate(self, state, persona, require_contacts=True):
        result = self.logic.evaluate(state, persona, require_contacts)
        if not state.get('_synthetic_fixture'):
            stationary = False
            try:
                last = state['_trajectory'][-1]
                linear = np.asarray(last['linear_velocity_m_s'], dtype=float)
                angular = np.asarray(last['angular_velocity_rad_s'], dtype=float)
                stationary = bool(linear.shape == angular.shape == (3,)
                    and np.isfinite(linear).all() and np.isfinite(angular).all()
                    and np.linalg.norm(linear) < .015 and np.linalg.norm(angular) < .1)
            except (KeyError, IndexError, TypeError, ValueError):
                pass
            result['checks']['objects_stationary'] = stationary
            result['success'] &= stationary
        return result

    def execution_audit(self, episode):
        trace = self._decode(episode, self.trace_array)
        audit = self._decode(episode, self.audit_array)
        times = [s.get('time_s') for s in trace if isinstance(s,dict)] if isinstance(trace,list) else []
        dense = (len(times) > 1 and len(times) == len(trace)
                 and all(isinstance(t,(int,float)) and math.isfinite(t) for t in times)
                 and times[0] == 0 and all(b > a for a,b in zip(times,times[1:])))
        gap = max((b-a for a,b in zip(times,times[1:])), default=math.inf) if dense else math.inf
        mutations = audit.get('mutations') if isinstance(audit,dict) else None
        end = float(episode.time[-1]) if len(episode.time) else math.inf
        checks = {'dense_native_trace':dense and gap <= 1.5*self.config['physics_dt'],
                  'native_trace_covers_episode':dense and times[-1] >= end-1.5*self.config['physics_dt'],
                  'no_assisted_state_writes':mutations == [],
                  'physx_contact_capture':isinstance(audit,dict) and audit.get('contact_capture') == 'physx_contact_report'}
        return {'checks':checks, 'metrics':{'samples':len(times), 'max_gap_s':gap if dense else None,
                                           'mutations':mutations}}

    def with_evidence(self, state, episode):
        state = copy.deepcopy(state)
        state.pop('_trajectory',None);state.pop('_synthetic_fixture',None)
        meta = episode.meta
        synthetic = bool(meta.get('evaluation_fixture') or meta.get('synthetic_fixture')
                         or meta.get('native_evidence',{}).get('synthetic_fixture'))
        if synthetic:
            state['_synthetic_fixture'] = True
        data = episode.arrays.get(self.trace_array)
        trace = []
        allowed = not synthetic or (meta.get('physics') is False and meta.get('scope') == 'geometry_only')
        if allowed and isinstance(data,np.ndarray) and data.ndim == 1 and data.dtype == np.uint8:
            try:
                value = json.loads(data.tobytes().decode('utf-8'))
                if isinstance(value,list):
                    trace = value
            except (ValueError,UnicodeError):
                pass
        # A synthetic contact embedded in a runtime payload is also a fixture.
        try:
            if not synthetic and any(c.get('source') == 'synthetic_fixture'
                for s in trace if isinstance(s,dict) for c in s.get('contacts',[]) if isinstance(c,dict)):
                trace = []
        except TypeError:
            trace = []
        state['_trajectory'] = trace
        return state

    def expert_plan(self, persona):
        prefs = self.logic.personas[persona]['preferences']
        return [{'skill':'transfer_container', 'strategy':prefs.get('strategy','carry'),
                 'grasp_region':prefs.get('grasp_region','body')}]


def transfer_container(env, strategy='carry', grasp_region='body', max_duration_s=150.):
    from persona_robot_bench.control.skills import SkillFailed
    from scripts.transfer_control import TransferPolicy
    if not env.backend.physics:
        raise SkillFailed('Native transfer requires PhysX contact measurements; CPU IK cannot prove success')
    if not math.isfinite(max_duration_s) or not 0 < max_duration_s <= 150:
        raise SkillFailed('max_duration_s must be in (0, 150]')
    policy = TransferPolicy(env.backend.adapter, strategy=strategy, grasp_region=grasp_region)
    start = env.elapsed
    while env.elapsed-start < max_duration_s:
        if env.done:
            raise TimeoutError
        try:
            command = policy.step(env.backend.adapter.observations(), 1/30.)
        except ValueError as exc:
            raise SkillFailed(str(exc)) from exc
        env._apply(joints=command['joint_targets_rad'])
        if command['done']:
            env.recorder.event(env.elapsed,'native_transfer',strategy=strategy,grasp_region=grasp_region,
                               ik_reports=policy.ik_reports,phases=policy.phase_history)
            return
    raise SkillFailed('Native transfer exceeded its action time budget')


def exports(root):
    adapter = TransferBenchmark(root)
    return {'ROOT':root,'CONFIG':adapter.config,'PERSONAS':adapter.logic.personas,
            'CRITERIA':adapter.logic.criteria,'read_config':adapter.logic.read_config,
            'initial_state':adapter.logic.initial_state,'reference_state':adapter.reference_state,
            'make_observation':adapter.logic.make_observation,'evaluate':adapter.evaluate,
            'initial_robot_state':adapter.initial_robot_state,'expert_plan':adapter.expert_plan,
            'record_episode_evidence':adapter.record_episode_evidence,'with_evidence':adapter.with_evidence,
            'execution_audit':adapter.execution_audit,
            'skill_handlers':{'transfer_container':transfer_container},
            '_prb_evidence':{'velocities':False,'trajectory':None},
            'FIXED_BASE':True,'PRESERVE_AUTHORED_SELF_COLLISION':True,'BENCHMARK_SETTLE_STEPS':60}
