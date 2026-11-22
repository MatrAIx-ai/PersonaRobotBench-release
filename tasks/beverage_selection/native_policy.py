"""Ground-truth IK baseline using native G1 fingers, never attachments/pose writes.

The external policy protocol remains factory(task) -> step(observation, dt),
returning joint_targets_rad and done. This is a fixed-layout baseline, not a
learned vision policy or a hardware controller.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from beverage_selection._support.kinematics import USDJointKinematics
from beverage_selection._support.motion import arm_joint_names, read_joint_positions
from beverage_selection._support.clearance import IdleArmPlanner

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT/'config/physical_execution.json').read_text())


class NativeGraspPolicy:
    def __init__(self, task, control='baseline'):
        import omni.usd
        if control not in ('baseline', 'wrong_drink', 'noop', 'drop'):
            raise ValueError('Unknown control')
        self.control = control
        self.k = USDJointKinematics(omni.usd.get_context().get_stage())
        self.idle = IdleArmPlanner(omni.usd.get_context().get_stage(),self.k)
        self.q = read_joint_positions(task.robot)
        # Measured contacts may deflect a joint slightly beyond a drive limit.
        # Commands must remain within limits; measured-limit auditing is separate.
        self.q = {n:float(np.clip(v,self.k.by_name[n].lower,self.k.by_name[n].upper))
                  for n,v in self.q.items()}
        self.link = '/World/Robot/left_hand/left_hand_palm_link'
        self.names = arm_joint_names('left') + ['waist_yaw_joint']
        self.moving_names = self.names + arm_joint_names('right')
        self.home_q = self.q.copy()
        self.tcp = np.asarray(SETTINGS['tcp_local_m'])
        self.rotation = Rotation.from_euler('z',90,degrees=True).as_matrix()
        self.side_rotation = Rotation.from_euler('z',0,degrees=True).as_matrix()
        chosen_persona = ('B' if task.persona == 'A' else 'A') if control == 'wrong_drink' else task.persona
        self.selected = 'sparkling_water' if chosen_persona == 'A' else 'orange_juice'
        self.rotation = Rotation.from_euler('z',90 if self.selected=='sparkling_water' else 45,degrees=True).as_matrix()
        self.bottle = np.asarray(task.object_state()[self.selected]['position'])
        self.bottle[2] = SETTINGS['grasp_height_m']
        self.closed = SETTINGS['closed_hand_rad']
        self.opened = {n:0. for n in self.closed}
        self.index, self.elapsed = 0, 0.
        self.motion = None
        self.saved_paths = {}
        self.ik_reports = []
        self.phase_history = []
        self.phases = [('initial','hold',.5)]
        if control == 'noop':
            self.phases = [('noop','hold',3.)]
        else:
            b = self.bottle
            self.phases += [
                ('ready','move',[-.30,-.15,SETTINGS['grasp_height_m']+.17],self.rotation,3.),
                ('pregrasp','move',b+[0,-.14,.17],self.rotation,2.),
                ('overhead','move',b+[0,0,.17],self.rotation,2.),
                ('approach','move',b,self.rotation,2.),
                ('close','fingers',self.closed,1.),
                ('lift','move',b+[0,0,.10],self.rotation,2.),
                ('retreat','move',b+[0,-.12,.10],self.rotation,2.)]
            if control == 'drop':
                # Release over open floor, outside both feet and before delivery.
                # The original retreat-only release could bounce into the ankles.
                self.phases += [
                    ('drop_clearance','move',[-.50,-.15,SETTINGS['grasp_height_m']+.10],self.rotation,3.),
                    ('intentional_drop','fingers',self.opened,1.),('drop_settle','hold',2.)]
            else:
                goal = np.array([.30,-.35,SETTINGS['grasp_height_m']+.10])
                self.phases += [
                    ('clearance_lift','move',b+[0,-.12,.14],self.rotation,2.),
                    ('front_crossing','move',[.30,-.12,SETTINGS['grasp_height_m']+.14],self.side_rotation,4.),
                    ('transfer','move',goal,self.side_rotation,4.),
                    ('lower','move',goal+[0,0,-.115],self.side_rotation,2.),
                    ('release','fingers',self.opened,1.),
                    ('withdraw','move',goal+[0,0,.13],self.side_rotation,2.),
                    ('settle','hold',1.),
                    ('return_front','move',[.30,-.12,SETTINGS['grasp_height_m']+.14],self.side_rotation,3.),
                    ('align_front','align','front_crossing',2.),
                    *[('return_'+phase,'reverse',phase) for phase in
                      ('front_crossing','clearance_lift','retreat','lift','approach','overhead','pregrasp','ready')],
                    ('rest','hold',1.)]

    def _start(self, observation):
        phase = self.phases[self.index]
        name,kind = phase[:2]
        self.phase_history.append({'phase':name,'time_s':observation.get('time_s')})
        if kind == 'hold':
            self.motion = {'kind':kind,'duration':phase[2],'dwell':0.}
        elif kind == 'reverse':
            original=self.saved_paths[phase[2]]
            knots=list(reversed(original['knots']))
            weights=np.array([max(abs(knots[i+1][n]-knots[i][n]) for n in self.moving_names) for i in range(len(knots)-1)])
            cumulative=np.r_[0,np.cumsum(np.maximum(weights,1e-9))];cumulative/=cumulative[-1]
            self.motion={'kind':'move','knots':knots,'cumulative':cumulative,
                         'duration':original['duration'],'dwell':.5}
        elif kind == 'align':
            target={n:self.saved_paths[phase[2]]['knots'][-1][n] for n in self.moving_names}
            duration=max(phase[3],1.875*max(abs(target[n]-self.q[n]) for n in target)/SETTINGS['max_joint_speed_rad_s'])
            self.motion={'kind':'joints','target':target,'start':self.q.copy(),'duration':duration,'dwell':.5}
        elif kind in ('fingers', 'joints'):
            self.motion = {'kind':kind,'target':phase[2],'start':self.q.copy(),'duration':phase[3],'dwell':.5}
        else:
            point,rot,duration = np.asarray(phase[2]),phase[3],phase[4]
            start = self.k.fk(self.q,self.link)
            startp = (start @ np.r_[self.tcp,1])[:3]
            rv = Rotation.from_matrix(rot @ start[:3,:3].T).as_rotvec()
            count = max(2,math.ceil(np.linalg.norm(point-startp)/.01),math.ceil(np.linalg.norm(rv)/.04))
            knots=[self.q.copy()];work=self.q.copy();metadata=[]
            for fraction in np.linspace(0,1,count+1)[1:]:
                target,report = self.k.solve(
                    self.link,startp+fraction*(point-startp),work,self.names,local_point=self.tcp,
                    target_rotation=Rotation.from_rotvec(fraction*rv).as_matrix()@start[:3,:3],
                    position_tolerance=.004,joint_bounds={'waist_yaw_joint':(-1.3,.45 if self.selected=='sparkling_water' else .8),
                    'left_shoulder_roll_joint':(.12,2.2),'left_wrist_yaw_joint':(-1.5,1.5),'left_wrist_pitch_joint':(-1.35,1.35)})
                work.update(target)
                work.update(self.idle.choose(work))
                knots.append(work.copy());metadata.append(report)
            weights=np.array([max(abs(knots[i+1][n]-knots[i][n]) for n in self.moving_names) for i in range(len(knots)-1)])
            cumulative=np.r_[0,np.cumsum(np.maximum(weights,1e-9))]
            duration=max(duration,1.875*cumulative[-1]/SETTINGS['max_joint_speed_rad_s'])
            cumulative/=cumulative[-1]
            self.motion={'kind':kind,'knots':knots,'cumulative':cumulative,'duration':duration,'dwell':.5}
            self.saved_paths[name]=self.motion
            self.ik_reports.append({'phase':name,'target_tcp_m':point.tolist(),'duration_s':duration,
                'max_position_error_m':max(m['position_error_m'] for m in metadata),
                'max_orientation_error_rad':max(m['orientation_error_rad'] for m in metadata)})
        self.elapsed=0.

    def step(self, observation, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Positive finite dt required')
        if self.index >= len(self.phases):
            return {'joint_targets_rad':self.q.copy(),'done':True,'phase':'complete'}
        if self.motion is None:
            self._start(observation)
        m=self.motion
        t=min(1.,self.elapsed/m['duration'])
        if m['kind'] in ('fingers','joints'):
            self.q.update({n:m['start'][n]+(10*t**3-15*t**4+6*t**5 if m['kind']=='joints' else t)*(v-m['start'][n]) for n,v in m['target'].items()})
        elif m['kind']=='move':
            f=10*t**3-15*t**4+6*t**5
            cumulative=m['cumulative'];knots=m['knots']
            i=min(len(knots)-2,max(0,int(np.searchsorted(cumulative,f,side='right')-1)))
            blend=(f-cumulative[i])/(cumulative[i+1]-cumulative[i])
            self.q.update({n:knots[i][n]+blend*(knots[i+1][n]-knots[i][n]) for n in self.moving_names})
        phase=self.phases[self.index][0]
        self.elapsed+=dt
        if self.elapsed >= m['duration']+m['dwell']:
            self.index+=1;self.motion=None
        return {'joint_targets_rad':self.q.copy(),'done':False,'phase':phase}


def create_policy(task):
    return NativeGraspPolicy(task)
