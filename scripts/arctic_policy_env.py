"""CPU callback adapter for future measured ARCTIC skill execution.

This module neither starts Isaac nor calls a model. Only its injected advance
callback can move robot motors. It never commands an object or supplies a task
solution, source trajectory, waypoint, or task-success decision to the policy.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arctic_autonomous_policy import response_schema, SUPPORTED, MAX_ACTIONS, MAX_DECISIONS
from arctic_grab_registry import NUMERIC_ROUNDOFF_RAD
from persona_robot_bench.external_controller import ControllerError, _validate, atomic_json
from v2d_contact_astra_policy import MODEL, EFFORT
from arctic_motor_skills import (validate_motor_capabilities, validated_hand_commands,
                                WRIST_JOINT_NAMES, reviewed_close_positions, MOTOR_ZERO_EPS_RAD)

SCOPE = 'MEASURED_ARCTIC_CALLBACK_SKILL_ENVIRONMENT_NOT_TASK_SUCCESS'
OBSERVATION_VERSION = 'v5'


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


class ArcticPolicyEnvironment:
    """Adapt genuine SDK callbacks to the existing AutonomousPlanner/run_loop.

    read_state returns a fresh actual frame without appending a trace row.
    advance(target, duration, label) must advance genuine physics using only
    robot motor targets. get_motor_targets returns the current motor command.
    bounded_hand_target uses the driver's reviewed motor-bound helper signature.
    recordpath is either autonomous_events.json or its containing directory.
    """
    def __init__(self,spec,dof_names,read_state,get_motor_targets,advance,bounded_hand_target,
                 recordpath,*,sim_budget=180.,close_fraction=.9,terminal_hold=2.,physics_step_s=1/240,
                 decision_count=None,max_actions=12,max_decisions=6):
        self.spec=copy.deepcopy(spec);self.names=list(dof_names)
        self.read_state=read_state;self.get_motor_targets=get_motor_targets
        self.advance=advance;self.bounded_hand_target=bounded_hand_target
        if not all(callable(x) for x in (read_state,get_motor_targets,advance,bounded_hand_target)):
            raise ValueError('Actual state, motor and physics callbacks are required')
        if decision_count is not None and not callable(decision_count):raise ValueError('decision_count must be a callback or None')
        for name,value,ceiling in [('max_actions',max_actions,MAX_ACTIONS),('max_decisions',max_decisions,MAX_DECISIONS)]:
            if type(value) is not int or not 0<value<=ceiling:raise ValueError(name+' is outside the reviewed protocol bounds')
        self.decision_count=decision_count;self.max_actions=max_actions;self.max_decisions=max_decisions
        self.executed_actions=0
        if spec.get('number') not in SUPPORTED or spec['source']['source_sample']['sample_id']!=SUPPORTED[spec['number']]['sample_id']:
            raise ValueError('Only the exact reviewed ARCTIC source identity is supported')
        if len(self.names)!=len(set(self.names)) or any('drive_'+a not in self.names for a in 'xyz'):
            raise ValueError('Unique actual motor names and all three carriage axes are required')
        self.motor_capabilities=(validate_motor_capabilities(spec['motor_capabilities'])
                                 if spec.get('motor_capabilities') is not None else None)
        self.limit=spec['workspace_limit_m']
        response=(response_schema(self.limit,motor_capabilities=self.motor_capabilities)
                  if self.motor_capabilities is not None else response_schema(self.limit))
        self.action_schema=response['properties']['steps']['items']['properties']['action']
        if not _finite(sim_budget) or not 0<sim_budget<=180.:
            raise ValueError('Policy simulation budget must be positive and at most 180 seconds')
        if not _finite(close_fraction) or not 0<=close_fraction<=1:
            raise ValueError('Closing fraction must lie within [0,1]')
        if terminal_hold!=2. or type(terminal_hold) is bool:
            raise ValueError('The prospective terminal motor hold must be exactly 2 seconds')
        if not _finite(physics_step_s) or not 1/10000<=physics_step_s<=1/60:
            raise ValueError('Declared physics step must be within [1/10000,1/60] seconds')
        self.physics_step_s=float(physics_step_s);self.per_step_tolerance_s=1e-7
        self.budget=float(sim_budget);self.close_fraction=float(close_fraction);self.terminal_hold=2.
        if self.budget<self._timing(self.terminal_hold)['maximum_elapsed_s']:
            raise ValueError('Budget cannot accommodate the whole-step terminal hold and callback tolerance')
        self.base=next(p for p in spec['object_bodies'] if p.endswith('/bottom'))
        self.contact_object=spec.get('grasp_object_body',self.base)
        if self.contact_object not in spec['object_bodies']:
            raise ValueError('The prospectively fixed grasp object body must be an actual native part')
        self.thumb=spec['thumb_contact_body'];self.selected=spec['contact_body']
        if self.thumb==self.selected or any(p not in spec['hand_links'].values() for p in [self.thumb,self.selected]):
            raise ValueError('Distinct exact native hand-body contact bindings are required')
        self.authored_table_observation=self._authored_table_geometry()
        self.limits=copy.deepcopy(spec['hand_joint_limits_rad'])
        if any(name not in self.names or not lo<=0<=hi for name,(lo,hi) in self.limits.items()):
            raise ValueError('Neutral opening must lie inside every original hand joint limit')
        if self.motor_capabilities is not None:
            if self.motor_capabilities['finger_joint_limits_rad']!=self.limits:
                raise ValueError('Declared motor capabilities differ from actual native finger limits')
            if (self.motor_capabilities['wrist_enabled']
                    and any(name not in self.names for name in WRIST_JOINT_NAMES)):
                raise ValueError('Declared wrist capability lacks actual rotation motor readback')
        self.close_positions,self.close_target_roundoff=reviewed_close_positions(
            spec['source']['hand_joints'],self.limits,self.close_fraction)
        self.events_path=Path(recordpath)
        if self.events_path.suffix!='.json':self.events_path/='autonomous_events.json'
        if self.events_path.exists():raise ValueError('Use a fresh autonomous event path')
        self.finished=False;self.last_status='not_started';self.events=[]
        self.start_time=self._state()['t'];self.last_time=self.start_time
        self._targets()  # validate the actual command vector, without modifying it

    def _state(self):
        frame=self.read_state()
        if not isinstance(frame,dict) or not _finite(frame.get('t')) or frame['t']<0:
            raise RuntimeError('Invalid actual physics clock')
        if hasattr(self,'last_time') and frame['t']<self.last_time-1e-9:
            raise RuntimeError('Actual physics clock went backwards')
        values=np.asarray(frame['joint_positions'])
        if values.shape!=(len(self.names),) or not np.isfinite(values).all():
            raise RuntimeError('Actual robot joint readback is invalid')
        for path in list(self.spec['hand_links'].values())+self.spec['object_bodies']:
            body=frame['bodies'][path];p=np.asarray(body['position_m']);q=np.asarray(body['quaternion_wxyz'])
            if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1)>1e-3:
                raise RuntimeError('Invalid measured native rigid-body pose: '+path)
        for key,body in [('selected_contact_patch',self.selected),('thumb_contact_patch',self.thumb)]:
            patch=frame[key]
            if patch.get('body_pair')!=[self.contact_object,body]:raise RuntimeError('Actual contact patch body binding changed')
            if not _finite(patch.get('normal_force_N')) or patch['normal_force_N']<0:
                raise RuntimeError('Invalid measured pair contact force')
            vector=np.asarray(patch['force_vector_N'])
            if vector.shape!=(3,) or not np.isfinite(vector).all():raise RuntimeError('Invalid actual contact force vector')
        self._part_contacts(frame)
        json.dumps(frame,allow_nan=False)
        self.last_time=frame['t']
        return frame

    def _part_contacts(self,frame):
        """Require every measured object row/hand pair, never infer an empty row."""
        try:
            other=frame['explicit_hand_body_other_part_contact_patches']
            base=frame['explicit_hand_body_base_contact_patches']
            declared=frame['object_hand_contact_coverage']
        except KeyError as error:raise RuntimeError('Missing actual articulated-part contact coverage') from error
        if not isinstance(other,dict) or self.base in other or not isinstance(base,dict):
            raise RuntimeError('Invalid actual articulated-part contact coverage')
        parts={self.base:base,**other};hand_bodies=set(self.spec['hand_links'].values())
        if (set(parts)!=set(self.spec['object_bodies']) or declared.get('object_rows')!=self.spec['object_bodies']
                or declared.get('complete') is not True or declared.get('hand_body_count')!=len(hand_bodies)
                or declared.get('pair_count')!=len(parts)*len(hand_bodies)):
            raise RuntimeError('Missing or inconsistent actual object-row/hand-pair coverage')
        for row,object_body in enumerate(self.spec['object_bodies']):
            pairs=parts[object_body]
            if not isinstance(pairs,dict) or set(pairs)!=hand_bodies:
                raise RuntimeError('A measured object part is missing native hand-body pairs')
            for hand_body,patch in pairs.items():
                if patch.get('body_pair')!=[object_body,hand_body] or patch.get('object_row')!=row:
                    raise RuntimeError('Actual object-part contact body/row binding changed')
                if (type(patch.get('valid')) is not bool or not _finite(patch.get('normal_force_N'))
                        or patch['normal_force_N']<0 or not _finite(patch.get('slip_speed_m_s'))
                        or patch['slip_speed_m_s']<0):
                    raise RuntimeError('Invalid actual object-part force/slip observation')
                vector=np.asarray(patch.get('force_vector_N'))
                if vector.shape!=(3,) or not np.isfinite(vector).all():
                    raise RuntimeError('Invalid actual object-part force vector')
        chosen=parts[self.contact_object]
        if chosen[self.selected]!=frame['selected_contact_patch'] or chosen[self.thumb]!=frame['thumb_contact_patch']:
            raise RuntimeError('Scored patch differs from its prospectively fixed actual object-row binding')
        return parts

    def _targets(self):
        target=np.asarray(self.get_motor_targets()).copy()
        if target.shape!=(len(self.names),) or not np.isfinite(target).all():
            raise RuntimeError('Current motor target vector is invalid')
        return target

    def _retained_target(self,name,value):
        """An unmentioned motor keeps its target. Source first-frame values, or a float32 limit value, can sit
        outside a joint limit by serialization roundoff, which the registry tolerates; only that roundoff is
        snapped to the limit. Anything further still fails the driver's limit check, and requested targets are
        validated separately without clipping."""
        lower,upper=self.limits[name]
        if lower-NUMERIC_ROUNDOFF_RAD<=value<lower:return lower
        if upper<value<=upper+NUMERIC_ROUNDOFF_RAD:return upper
        return value

    def _timing(self,requested):
        steps=int(round(requested/self.physics_step_s))
        return {'requested_duration_s':float(requested),'commanded_physics_steps':steps,
                'commanded_duration_s':steps*self.physics_step_s,
                'maximum_elapsed_s':steps*(self.physics_step_s+self.per_step_tolerance_s),
                'physics_step_s':self.physics_step_s,'per_step_tolerance_s':self.per_step_tolerance_s,
                'quantization':'nearest whole physics step; Python round ties to even'}

    @staticmethod
    def _body_observation(body,kinematics=False):
        keys=('position_m','quaternion_wxyz')
        if kinematics:keys+=('velocity','center_of_mass_local_m','center_of_mass_world_m','velocity_reference')
        return {key:copy.deepcopy(body[key]) for key in keys if key in body}

    def _action_decision_budget(self):
        decisions=self.decision_count() if self.decision_count is not None else None
        if decisions is not None and (type(decisions) is not int or not 0<=decisions<=self.max_decisions):
            raise RuntimeError('Actual policy decision count exceeds its declared budget or is invalid')
        return {'executed_actions':self.executed_actions,'remaining_actions':self.max_actions-self.executed_actions,
                'max_actions':self.max_actions,'executed_decisions':decisions,
                'remaining_decisions':None if decisions is None else self.max_decisions-decisions,
                'max_decisions':self.max_decisions,'decision_count_available':self.decision_count is not None,
                'action_count_semantics':'handled action attempts, including recorded failures; observe() reads do not consume actions'}

    def _aabb(self,body,points):
        local=np.asarray(points)
        if local.ndim!=2 or local.shape[1]!=3 or len(local)<4 or not np.isfinite(local).all():
            raise RuntimeError('Frozen owned collider vertices are unavailable')
        world=Rotation.from_quat(body['quaternion_wxyz'],scalar_first=True).apply(local)+body['position_m']
        return {'minimum_m':world.min(0).tolist(),'maximum_m':world.max(0).tolist(),
                'center_m':((world.min(0)+world.max(0))/2).tolist(),'source':'frozen_native_collision_vertices_and_actual_body_pose'}

    def _scored_pair_landmarks(self,hand):
        result={'available':False,'selected_body':self.selected,'opposing_body':self.thumb,
            'source':'frozen native INPUT collider bounds transformed by current measured body poses',
            'cooked_shape_equivalence_validated':False,'contact_or_force_inferred':False}
        try:
            selected=np.asarray(hand[self.selected]['collision_aabb_world']['center_m'],dtype=float)
            opposing=np.asarray(hand[self.thumb]['collision_aabb_world']['center_m'],dtype=float)
            if selected.shape!=(3,) or opposing.shape!=(3,) or not np.isfinite(np.r_[selected,opposing]).all():
                raise ValueError('Invalid current input-collider centers')
        except (KeyError,TypeError,ValueError):
            result['reason']='Frozen selected/opposing input-collider geometry is unavailable; no body-origin proxy substituted'
            return result
        result.update(available=True,selected_input_aabb_center_world_m=selected.tolist(),
            opposing_input_aabb_center_world_m=opposing.tolist(),
            scored_pair_input_aabb_midpoint_world_m=((selected+opposing)/2).tolist())
        return result

    def _authored_table_geometry(self):
        """Frozen static authoring metadata, never a measured-current pose."""
        result={'body':self.spec['support_body'],'top_z_m':self.spec['table_top_m'],
            'geometry_available':False,'geometry_basis':'UNAVAILABLE_NO_FROZEN_METADATA',
            'current_pose_available':False,'contact_or_force_inferred':False}
        metadata=self.spec.get('authored_table_geometry')
        if metadata is None:
            result['reason']='No exact authored table geometry was frozen; XY bounds are not guessed'
            return result
        required={'schema_version','body','primitive_type','collider_points_body_m',
            'body_pose_world_at_build','world_aabb_at_build','source'}
        if (not isinstance(metadata,dict) or set(metadata)!=required or
                metadata['schema_version']!='arctic.authored_table_geometry/1' or
                metadata['body']!=self.spec['support_body'] or metadata['primitive_type']!='Cube'):
            raise ValueError('Invalid frozen authored table identity/schema')
        try:
            local=np.asarray(metadata['collider_points_body_m'],dtype=float)
            pose=metadata['body_pose_world_at_build'];p=np.asarray(pose['position_m'],dtype=float)
            q=np.asarray(pose['quaternion_wxyz'],dtype=float)
            box=metadata['world_aabb_at_build'];lo=np.asarray(box['minimum_m'],dtype=float)
            hi=np.asarray(box['maximum_m'],dtype=float)
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError('Missing frozen authored table geometry') from error
        if (local.shape!=(8,3) or p.shape!=(3,) or q.shape!=(4,) or lo.shape!=(3,) or hi.shape!=(3,) or
                not np.isfinite(np.r_[local.ravel(),p,q,lo,hi]).all() or
                abs(np.linalg.norm(q)-1)>1e-9 or np.any(lo>=hi)):
            raise ValueError('Invalid frozen authored table corners/pose/bounds')
        local_lo,local_hi=local.min(0),local.max(0)
        if (np.any(local_hi<=local_lo) or not np.allclose(local_lo,-local_hi,atol=1e-9,rtol=0)):
            raise ValueError('Authored Cube metric corners must be centered on its rigid body origin')
        lower=np.isclose(local,local_lo,atol=1e-9,rtol=0)
        upper=np.isclose(local,local_hi,atol=1e-9,rtol=0)
        if not np.all(lower|upper) or len(set(map(tuple,upper.tolist())))!=8:
            raise ValueError('Authored Cube requires eight unique Cartesian metric corners')
        rotation=Rotation.from_quat(q,scalar_first=True)
        world=rotation.apply(local)+p
        if (not np.allclose(world.min(0),lo,atol=1e-9,rtol=0) or
                not np.allclose(world.max(0),hi,atol=1e-9,rtol=0) or
                abs(float(hi[2])-self.spec['table_top_m'])>1e-9):
            raise ValueError('Frozen authored table pose/corners/AABB/top disagree')
        matrix=rotation.as_matrix()
        horizontal=bool(np.allclose(matrix[:,2],[0.,0.,1.],atol=1e-9,rtol=0))
        permutation=np.isclose(np.abs(matrix),1.,atol=1e-9,rtol=0).astype(int)
        axis_aligned=horizontal and bool(np.all(permutation.sum(0)==1) and np.all(permutation.sum(1)==1)
            and np.allclose(np.abs(matrix),permutation,atol=1e-9,rtol=0))
        result.update(geometry_available=True,geometry_basis='FROZEN_AUTHORED_STATIC_BUILD',
            authored_geometry_schema_version=metadata['schema_version'],primitive_type='Cube',
            authored_world_corners_m=world.tolist(),authored_world_aabb_m={'minimum_m':lo.tolist(),'maximum_m':hi.tolist()},
            authored_world_xy_bounds_m={'minimum_m':lo[:2].tolist(),'maximum_m':hi[:2].tolist()},
            horizontal_top_face=horizontal,axis_aligned_xy_edges=axis_aligned,
            geometry_source='Exact frozen authored Cube size and composed transform; no current table readback',
            bound_scope='World AABB bounds; rotated-box edges must be read from the authored corners')
        return result

    def _input_aabb_gaps(self,hand,objects):
        entries=[]
        for obj in objects.values():
            for hand_body,value in hand.items():
                entry={'body_pair':[obj['body'],hand_body],'available':False}
                try:
                    a=obj['collision_aabb_world'];b=value['collision_aabb_world']
                    alo,ahi=np.asarray(a['minimum_m'],dtype=float),np.asarray(a['maximum_m'],dtype=float)
                    blo,bhi=np.asarray(b['minimum_m'],dtype=float),np.asarray(b['maximum_m'],dtype=float)
                    if (any(x.shape!=(3,) for x in (alo,ahi,blo,bhi)) or
                            not np.isfinite(np.r_[alo,ahi,blo,bhi]).all() or np.any(alo>ahi) or np.any(blo>bhi)):
                        raise ValueError('Invalid input AABB')
                    gap=np.maximum(np.maximum(alo-bhi,blo-ahi),0.)
                    entry.update(available=True,axis_gap_m=gap.tolist(),euclidean_gap_m=float(np.linalg.norm(gap)),
                        input_aabbs_overlap_or_touch=bool(np.all(gap==0.)))
                except (KeyError,TypeError,ValueError):
                    entry['reason']='One or both declared native input collider bounds are unavailable'
                entries.append(entry)
        return {'schema_version':'arctic.native_input_collider_aabb_gap/1','pairs':entries,
            'scope':'Uniform nonnegative separation lower bounds for frozen INPUT geometry only',
            'zero_semantics':'Input AABBs overlap or touch; does not establish surface contact, penetration or grasp',
            'cooked_shape_equivalence_validated':False,'SDK_surface_gap_certified':False,
            'contact_or_force_inferred':False,'normals_inferred':False}

    def observe(self):
        frame=self._state();targets=self._targets();objects={}
        for path in self.spec['object_bodies']:
            role='base' if path==self.base else 'cap'
            objects[role]={'body':path,**self._body_observation(frame['bodies'][path]),
                           'collision_aabb_world':self._aabb(frame['bodies'][path],self.spec['object_collider_points_body'][path])}
        kinematic_bodies={self.spec['palm_body'],self.selected,self.thumb}
        hand={path:self._body_observation(frame['bodies'][path],path in kinematic_bodies) for path in self.spec['hand_links'].values()}
        for path,points in self.spec.get('hand_collider_points_body',{}).items():
            if path not in hand:raise RuntimeError('Optional hand geometry belongs to an unmeasured body')
            hand[path]['collision_aabb_world']=self._aabb(frame['bodies'][path],points)
        pad_paths=[self.spec['hand_links'].get(name) for name in ['right_index_elastomer','right_thumb_elastomer']]
        if all(path in hand and 'collision_aabb_world' in hand[path] for path in pad_paths):
            index_center=np.array(hand[pad_paths[0]]['collision_aabb_world']['center_m'])
            thumb_center=np.array(hand[pad_paths[1]]['collision_aabb_world']['center_m'])
            midpoint=(index_center+thumb_center)/2
            landmarks={'available':True,'source':'current native owned-collider world AABB centers',
                'scope':'fingertip_pad_geometry_not_necessarily_the_scored_pair',
                'index_pad_body':pad_paths[0],'thumb_pad_body':pad_paths[1],
                'index_pad_center_world_m':index_center.tolist(),'thumb_pad_center_world_m':thumb_center.tolist(),
                'pad_midpoint_world_m':midpoint.tolist(),
                'palm_to_pad_midpoint_vector_m':(midpoint-np.array(frame['bodies'][self.spec['palm_body']]['position_m'])).tolist()}
        else:
            landmarks={'available':False,'scope':'fingertip_pad_geometry_not_necessarily_the_scored_pair',
                'reason':'Actual frozen owned collider geometry is unavailable for a native pad; no proxy landmark inferred'}
        raw_pairs=frame['explicit_hand_body_base_contact_patches']
        active_pairs={body:copy.deepcopy(patch) for body,patch in raw_pairs.items()
                      if patch['normal_force_N']!=0. or any(x!=0. for x in patch['force_vector_N'])}
        part_groups={}
        for object_body,pairs in self._part_contacts(frame).items():
            active={body:copy.deepcopy(patch) for body,patch in pairs.items()
                    if patch['normal_force_N']!=0. or any(x!=0. for x in patch['force_vector_N'])}
            valid_count=sum(p['valid'] is True for p in pairs.values())
            part_groups[object_body]={'object_body':object_body,'role':'base' if object_body==self.base else 'articulated_part',
                'measurements_valid':frame['contact_measurements_valid'] and valid_count==len(pairs),
                'expected_hand_pair_count':len(self.spec['hand_links']),'measured_hand_pair_count':len(pairs),
                'valid_hand_pair_count':valid_count,'inactive_pair_count':len(pairs)-len(active),
                'nonzero_hand_body_pairs':active}
        observation={'time_s':frame['t'],'scope':SCOPE,'observation_version':OBSERVATION_VERSION,
          'robot':{'joint_names':self.names.copy(),'joint_positions':copy.deepcopy(frame['joint_positions']),
                   'joint_units':['m' if n.startswith('drive_') else 'rad' for n in self.names],
                   'motor_targets':targets.tolist(),'hand_joint_limits_rad':copy.deepcopy(self.limits),
                   'motor_capabilities':copy.deepcopy(self.motor_capabilities),
                   'skill_motor_targets':{'open_hand':{name:0. for name in self.limits},
                                          'close_hand':self.close_positions.copy()},
                   'close_target_numerical_zero':{'absolute_zero_epsilon_rad':MOTOR_ZERO_EPS_RAD,
                        'corrections':copy.deepcopy(self.close_target_roundoff),
                        'scope':'Controller target roundoff only; original source arrays and native joint limits unchanged.'},
                   'motor_command_semantics':{'move_fixture':'Only XYZ carriage targets change; existing finger motor targets are retained. Success checks carriage tracking, not collision-free motion or acquisition.',
                     'failed_close_hand':'Closing targets remain applied after a failed contact postcondition; failure does not roll back motor targets.'}},
          'hand':{'palm_body':self.spec['palm_body'],'selected_contact_body':self.selected,
                  'opposing_contact_body':self.thumb,'contact_object_body':self.contact_object,
                  'rigid_bodies':hand,'geometric_landmarks':landmarks,
                  'scored_pair_input_geometry_landmarks':self._scored_pair_landmarks(hand)},'objects':objects,
          'native_input_collider_AABB_gap':self._input_aabb_gaps(hand,objects),
          'contacts':{'measurements_valid':frame['contact_measurements_valid'],
                      'selected':copy.deepcopy(frame['selected_contact_patch']),
                      'opposing':copy.deepcopy(frame['thumb_contact_patch']),
                      'nonzero_explicit_hand_body_base_pairs':active_pairs,
                      'explicit_hand_pair_count':len(raw_pairs),'inactive_pair_count':len(raw_pairs)-len(active_pairs),
                      'inactive_definition':'zero normal force and zero force vector; all original pairs remain in the raw trace',
                      'object_parts':part_groups,'object_part_coverage':copy.deepcopy(frame['object_hand_contact_coverage']),
                      'support_force_N':frame['support_contact_force_N'],'support_clearance_m':frame['support_clearance_m']},
          'passive_object_joint_positions_rad':copy.deepcopy(frame['passive_object_joint_positions_rad']),
          'table':copy.deepcopy(self.authored_table_observation),
          'workspace':{'limit_m_per_axis':self.limit,'offset_xyz_m_semantics':'absolute XYZ carriage displacements from reset mount frame'},
          'physics_timing':{'step_s':self.physics_step_s,'per_step_tolerance_s':self.per_step_tolerance_s,
                    'duration_quantization':'nearest whole physics step; Python round ties to even',
                    'terminal_hold':self._timing(self.terminal_hold)},
          'policy_state':{'last_status':self.last_status,'finished':self.finished,
             **self._action_decision_budget(),
             'elapsed_sim_seconds':frame['t']-self.start_time,'remaining_sim_seconds':max(0.,self.budget-(frame['t']-self.start_time)),
             'terminal_hold_reserved_s':self.terminal_hold,'task_success_evaluated':False}}
        json.dumps(observation,allow_nan=False)
        return observation

    def _failed(self,reason,**fields):
        self.last_status='failed'
        return {'status':'failed','finished':False,'reason':reason,'replan':True,'task_success_granted':False,**fields}

    def execute(self,action):
        if self.finished:return self._failed('Policy already terminated; no further motor actions are allowed')
        if self.executed_actions>=self.max_actions:return self._failed('Action budget exhausted; no motor commands changed',action_budget_exhausted=True)
        self._action_decision_budget()
        self.executed_actions+=1
        try:_validate(action,self.action_schema,'action')
        except (ControllerError,OverflowError) as error:return self._failed('Rejected action without motor changes: '+str(error))
        before=self._state();skill=action['skill'];target=self._targets()
        duration=self.terminal_hold if skill=='done' else action.get('duration_s',0.)
        reserve=0. if skill=='done' else self.terminal_hold
        timing=self._timing(duration);reserve_timing=self._timing(reserve)
        if before['t']-self.start_time+timing['maximum_elapsed_s']+reserve_timing['maximum_elapsed_s']>self.budget:
            return self._failed('Simulation budget would be exceeded; action rejected without motor changes',
                                budget_exhausted=True,timing={**timing,'actual_duration_s':None},
                                reserved_terminal_maximum_s=reserve_timing['maximum_elapsed_s'])
        if skill=='move_fixture':
            for axis,value in zip('xyz',action['offset_xyz_m']):target[self.names.index('drive_'+axis)]=value
        elif skill=='rotate_wrist':
            if self.motor_capabilities is None or not self.motor_capabilities['wrist_enabled']:
                return self._failed('No physical wrist rotation capability is declared; no motor commands changed')
            for name,value in zip(WRIST_JOINT_NAMES,action['angles_xyz_rad']):
                target[self.names.index(name)]=value
        elif skill=='command_hand_joints':
            try:positions=validated_hand_commands(action['joints'],self.limits)
            except ValueError as error:
                return self._failed('Rejected native finger targets without motor changes: '+str(error))
            complete={name:self._retained_target(name,float(target[self.names.index(name)])) for name in self.limits}
            complete.update(positions)
            target=self.bounded_hand_target(target,self.names,self.limits,complete)
        elif skill in ('open_hand','close_hand'):
            positions={name:0. for name in self.limits} if skill=='open_hand' else self.close_positions.copy()
            target=self.bounded_hand_target(target,self.names,self.limits,positions)
        target=np.asarray(target).copy()
        if target.shape!=(len(self.names),) or not np.isfinite(target).all():
            raise RuntimeError('Reviewed hand-target callback returned an invalid motor command')
        if skill!='observe':self.advance(target.copy(),timing['commanded_duration_s'],'policy:'+skill)
        after=self._state();elapsed=after['t']-before['t']
        observed_steps=None
        if 'observed_physics_step_callbacks' in before and 'observed_physics_step_callbacks' in after:
            observed_steps=after['observed_physics_step_callbacks']-before['observed_physics_step_callbacks']
            if type(observed_steps) is not int or observed_steps!=timing['commanded_physics_steps']:
                raise RuntimeError('Actual physics callback count differs from the whole-step command')
        if abs(elapsed-timing['commanded_duration_s'])>timing['commanded_physics_steps']*self.per_step_tolerance_s+1e-9:
            raise RuntimeError('Actual physics duration differs from the declared whole-step command')
        timing.update(actual_duration_s=elapsed,observed_physics_callback_steps=observed_steps)
        if after['t']-self.start_time>self.budget+1e-6:
            raise RuntimeError('Actual simulation budget exceeded its prospective bound')
        if skill=='move_fixture':
            actual=np.array([after['joint_positions'][self.names.index('drive_'+axis)] for axis in 'xyz'])
            error=float(np.linalg.norm(actual-np.asarray(action['offset_xyz_m'])))
            if error>.03:return self._failed('Measured carriage target error requires replanning',carriage_error_m=error,timing=timing)
        elif skill=='rotate_wrist':
            actual=np.array([after['joint_positions'][self.names.index(name)] for name in WRIST_JOINT_NAMES])
            error=float(np.max(np.abs(actual-np.asarray(action['angles_xyz_rad']))))
            if error>.03:
                return self._failed('Measured wrist motor target error requires replanning; targets remain applied',
                                    wrist_max_error_rad=error,timing=timing)
        elif skill=='command_hand_joints':
            requested=validated_hand_commands(action['joints'],self.limits)
            actual={name:after['joint_positions'][self.names.index(name)] for name in requested}
            self.last_status='success'
            return {'status':'success','finished':False,'elapsed_sim_seconds':elapsed,'timing':timing,
                    'task_success_granted':False,'requested_native_finger_targets_rad':requested,
                    'actual_native_finger_positions_rad':actual,
                    'maximum_finger_target_error_rad':max(abs(actual[name]-value) for name,value in requested.items()),
                    'reason':'Bounded finger motor targets applied; contacts may prevent tracking. This does not certify acquisition or task success.'}
        elif skill=='open_hand':
            maximum=float(max(abs(after['joint_positions'][self.names.index(name)]) for name in self.limits))
            if maximum>.1:
                return self._failed('Measured fingers have not reached neutral opening; targets remain applied; reobserve and replan',
                      max_abs_hand_angle_rad=maximum,opening_tolerance_rad=.1,timing=timing)
        elif skill=='close_hand':
            selected=after['selected_contact_patch'];thumb=after['thumb_contact_patch']
            vectors=np.array([selected['force_vector_N'],thumb['force_vector_N']]);magnitudes=np.linalg.norm(vectors,axis=1)
            cosine=float(np.dot(*vectors)/np.prod(magnitudes)) if np.all(magnitudes>0) else None
            valid=after['contact_measurements_valid'] and selected.get('valid') is True and thumb.get('valid') is True
            if not (valid and selected['normal_force_N']>1. and thumb['normal_force_N']>1. and cosine is not None and cosine<-.5):
                return self._failed('Actual fixed hand/body contacts do not establish opposed acquisition; reobserve and replan',
                     selected_force_N=selected['normal_force_N'],opposing_force_N=thumb['normal_force_N'],force_cosine=cosine,timing=timing)
        self.finished=skill=='done';self.last_status='success'
        return {'status':'success','finished':self.finished,'elapsed_sim_seconds':elapsed,
                'timing':timing,
                'task_success_granted':False,'reason':'Skill postcondition observed; independent task checker remains authoritative'}

    def record(self,events):
        """Keep the existing auditor's raw event LIST and a separate sidecar."""
        if not isinstance(events,list):raise ValueError('Autonomous events must be a list')
        prior_end=None;terminated=False
        for index,event in enumerate(events):
            if (not isinstance(event,dict) or type(event.get('index')) is not int or event.get('index')!=index or not isinstance(event.get('request_id'),str)
                    or not event['request_id'] or not _finite(event.get('start_s')) or not _finite(event.get('end_s'))
                    or event['end_s']<event['start_s'] or (prior_end is not None and event['start_s']<prior_end-1e-9)
                    or terminated):raise ValueError('Invalid ordered actual action event')
            _validate(event['action'],self.action_schema,'event.action')
            result=event['result']
            if result.get('status') not in ('success','failed') or type(result.get('finished',False)) is not bool:
                raise ValueError('Invalid action result evidence')
            if result.get('finished') and event['action']['skill']!='done':raise ValueError('Only done can terminate policy execution')
            terminated=result.get('finished',False);prior_end=event['end_s']
        copied=copy.deepcopy(events);json.dumps(copied,allow_nan=False)
        if (len(copied)<len(self.events) or json.dumps(copied[:len(self.events)],sort_keys=True)!=json.dumps(self.events,sort_keys=True)):
            raise ValueError('Previously recorded actual events cannot be changed or removed')
        atomic_json(self.events_path,copied);self.events=copied
        atomic_json(self.events_path.with_name('autonomous_environment.json'),
             {'scope':SCOPE,'model':MODEL,'reasoning_effort':EFFORT,'events_file':self.events_path.name,
              'observation_version':OBSERVATION_VERSION,**self._action_decision_budget(),
              'event_count':len(copied),'policy_finished':self.finished,'task_success_granted':False,
              'budget_origin_time_s':self.start_time,'sim_budget_s':self.budget,
              'terminal_hold_s':self.terminal_hold,'closing_fraction':self.close_fraction,
              'close_target_numerical_zero':{'absolute_zero_epsilon_rad':MOTOR_ZERO_EPS_RAD,
                                           'corrections':copy.deepcopy(self.close_target_roundoff)},
              'physics_step_s':self.physics_step_s,'per_step_tolerance_s':self.per_step_tolerance_s,
              'duration_quantization':'nearest whole physics step; Python round ties to even',
              'source_persona_outcome':'NOT_VALIDATED','designed_persona_outcome':'N/A'})


__all__=['ArcticPolicyEnvironment','SCOPE','OBSERVATION_VERSION']
