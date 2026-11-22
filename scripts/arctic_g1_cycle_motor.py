"""Motor-only execution of one model-authorized authored-cycle goal at a time.

The supplied numeric helpers are the exact frozen run08 controller functions.
This adapter owns no object/root/hinge setter and does not choose later goals.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import numpy as np


class GoalMotorController:
    def __init__(self,carrier,read_state,config,helpers,kinematics,validate_action,ledger_path):
        self.carrier,self.read_state,self.config,self.helpers=carrier,read_state,config,helpers
        self.model=kinematics(**config['native_kinematics']);self.validate_action=validate_action
        self.callbacks=0;self.intervals=0;self.approached=False;self.commanded_goal=0.;self.contact_start=None
        self.ledger=Path(ledger_path).open('x',buffering=1)
        self.prefix=config['calls'][:6]
        if [c['duration_s']for c in self.prefix]!=[1.,3.,2.,2.,2.,2.]or sum(c['duration_s']for c in self.prefix)!=12.:
            raise ValueError('Unknown qualified initial settling/approach prefix')
        if carrier.spec['physics_dt_s']!=config['dt_s']or set(carrier.names)!=set(self.model.limits):raise ValueError('Native motor interface differs')

    def validate_state(self,row):
        c=self.config
        self.helpers.validate_frame(row,callback=self.callbacks,dt=c['dt_s'],object_bodies=c['object_bodies'],filter_count=c['filter_count'])
        if abs(row['qdot_rad_s'])>c['max_observed_hinge_speed_rad_s']or not c['hinge_native_limits_rad'][0]-1e-4<=row['q_rad']<=c['hinge_native_limits_rad'][1]+1e-4:
            raise ValueError('Measured hinge escaped controller operating bounds')
        return row

    def _state(self):
        return self.validate_state(self.read_state())

    def _write(self,requested,record):
        h,c=self.helpers,self.config;carrier=self.carrier
        requested=h.native_float32(self.model,requested,current=carrier.command,max_delta=c['dt_s']*c['max_joint_target_rate_rad_s'])
        carrier.command=h.checked_command(self.model,carrier.command,requested,c['dt_s'],c['max_joint_target_rate_rad_s'])
        record.update(command_callback=self.callbacks+1,time_s=self.callbacks*c['dt_s'],interval_index=self.intervals,
            joint_names=carrier.names,joint_targets_rad=[carrier.command[n]for n in carrier.names])
        self.ledger.write(json.dumps(record,allow_nan=False)+'\n')
        carrier.robot.set_joint_position_targets(np.asarray([[carrier.command[n]for n in carrier.names]],dtype=np.float32))
        carrier.advance();carrier.t+=c['dt_s'];self.callbacks+=1
        self._state() # The unchanged native trace writer persists every row first.

    def _nominal(self,action,label):
        carrier=self.carrier;c=self.config;h=self.helpers
        target,count=self.validate_action(action,carrier.spec['joints'],carrier.command,dt=c['dt_s']);initial=dict(carrier.command)
        for i in range(count):
            if self.callbacks:self._state()
            u,_=h.cubic((i+1)*c['dt_s'],0.,count*c['dt_s'],0.,1.)
            self._write({n:initial[n]*(1-u)+target[n]*u for n in carrier.names},dict(kind=label))

    def initial_settle(self):
        if self.callbacks or self.intervals:raise ValueError('Initial settle may run once before any model goal')
        name=self.carrier.names[0]
        self._nominal(dict(duration_s=1.,joint_targets_rad={name:self.carrier.command[name]}),'declared_initial_settle')

    def _reference(self,command,elapsed):
        c=self.config;h=self.helpers
        if command['kind']=='hinge_goal':
            q,v=h.cubic(elapsed,0.,command['duration_s'],command['start_angle_rad'],command['goal_angle_rad'])
        else:q,v=command['goal_angle_rad'],0.
        preload,_=h.cubic(self.callbacks*c['dt_s'],self.contact_start,c['front_preload_onset_s'],.0009,c['front_preload_m'])
        phase=('opening' if command['goal']=='open' else 'closing') if command['kind']=='hinge_goal' else ('final_contact_hold' if command['goal_angle_rad']==.05 else 'retention' if command['goal_angle_rad']==1.65 else 'initial_contact_hold')
        return dict(c['front_map'],phase=phase,angle_rad=q,speed_rad_s=v,preload_m=preload)

    def _contact(self,command):
        c=self.config;h=self.helpers;carrier=self.carrier;count=round(command['duration_s']/c['dt_s'])
        if abs(count*c['dt_s']-command['duration_s'])>1e-9:raise ValueError('Goal duration differs from complete callbacks')
        for i in range(count):
            row=self._state();reference=self._reference(command,i*c['dt_s']);force=h.selected_normal(row,c['lid_index'],c['selected_filter_index'])
            desired,normal,detail=h.target(c,row,reference)
            requested,fit=h.bounded_solve(self.model,carrier.command,dict(c['continuous_front_finger_targets']),c['feature'],desired,normal,
                names=c['ik_names'],dt=c['dt_s'],rate=c['max_joint_target_rate_rad_s'])
            if fit['position_error_m']>c['max_target_position_error_m']or fit['normal_error_rad']>c['max_target_normal_error_rad']:
                raise ValueError('Bounded native IK cannot follow the measured contact map')
            self._write(requested,dict(kind='model_measured_contact_feedback',authorized_goal=copy.deepcopy(command),reference=reference,
                input_callback=self.callbacks,selected_normal_force_N=force,measured_hinge_rad=row['q_rad'],measured_hinge_velocity_rad_s=row['qdot_rad_s'],target=detail,fit=fit))

    def execute_goal(self,command):
        if self.callbacks<240:raise ValueError('Complete native initial settling before model actions')
        kind=command['kind'];c=self.config;self.intervals+=1
        if kind=='approach':
            if self.approached or command!=dict(kind='approach',duration_s=11.,finished=False):raise ValueError('Unreviewed approach or hidden regrasp')
            for call in self.prefix[1:]:self._nominal(call['action'],'model_authorized_approach')
            self.contact_start=self.callbacks*c['dt_s'];self.approached=True
        elif kind=='parked_hold':
            if self.approached or command.get('goal_angle_rad')is not None:raise ValueError('Wrong parked state')
            duration=command['duration_s']
            if not .5<=duration<=5.:raise ValueError('Parked hold outside reviewed motor bounds')
            name=self.carrier.names[0];self._nominal(dict(duration_s=duration,joint_targets_rad={name:self.carrier.command[name]}),'model_authorized_parked_hold')
        elif kind in('hinge_goal','contact_hold'):
            if not self.approached:raise ValueError('No measured approach acquired')
            if kind=='hinge_goal':
                expected={'open':(1.65,10.5),'close':(.05,9.9)}
                if command.get('goal')not in expected or (command['goal_angle_rad'],command['duration_s'])!=expected[command['goal']]or command['start_angle_rad']!=self.commanded_goal:raise ValueError('Unreviewed motor goal amplitude/duration')
            elif not .5<=command['duration_s']<=5. or command['goal_angle_rad']!=self.commanded_goal:raise ValueError('Contact hold changed the current goal')
            self._contact(command)
            if kind=='hinge_goal':self.commanded_goal=command['goal_angle_rad']
        else:raise ValueError('No motor implementation for this goal')
        row=self._state();force=self.helpers.selected_normal(row,c['lid_index'],c['selected_filter_index'])
        # Readiness is measured at the chosen interval boundary; it is not a
        # replacement task checker and supplies no implicit next phase.
        ready=(not self.approached or (abs(row['q_rad']-self.commanded_goal)<=c['transfer_gate_angle_error_rad']
            and abs(row['qdot_rad_s'])<=c['transfer_gate_speed_rad_s']and force>=c['transfer_gate_force_N']))
        return dict(status='success'if ready else'failed',reason=None if ready else'measured_goal_not_reached',
            measured_hinge_rad=row['q_rad'],measured_hinge_speed_rad_s=row['qdot_rad_s'],selected_normal_force_N=force,
            motor_target_writes_only=True,task_success_implied=False)

    def close(self):self.ledger.close()
