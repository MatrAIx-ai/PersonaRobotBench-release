"""Drive-only camera pickup and measured-grasp viewpoint transport."""
import numpy as np
from scipy.spatial.transform import Rotation
from tasks.beverage_selection._support.kinematics import USDJointKinematics
from tasks.beverage_selection._support.motion import arm_joint_names, read_joint_positions, JointSegment, JointTrajectory

class NativeCameraPolicy:

    def __init__(self, task, control='baseline'):
        if control not in ('baseline', 'wrong_view', 'noop'):
            raise ValueError('Unknown control')
        persona = ('B' if task.persona == 'A' else 'A') if control == 'wrong_view' else task.persona
        import omni.usd
        self.k = USDJointKinematics(omni.usd.get_context().get_stage())
        self.q = read_joint_positions(task.robot)
        self.selected = 'camera'
        self.persona = persona
        self.side = 'left'
        s = self.side
        self.link = f'/World/Robot/{s}_hand/{s}_hand_palm_link'
        self.tcp = [.085, -.085, 0]
        self.names = arm_joint_names(s) + ['waist_yaw_joint', 'waist_pitch_joint', 'waist_roll_joint']
        self.rot = Rotation.from_euler('z',90,degrees=True).as_matrix() @ Rotation.from_euler('x',90,degrees=True).as_matrix()
        b = np.array(task.object_state()[self.selected]['position']) + [0,-.015,0]
        closed={f'{s}_hand_{f}_{i}_joint':-.9 for f in ['index','middle'] for i in [0,1]}
        closed.update({f'{s}_hand_thumb_0_joint':0.,f'{s}_hand_thumb_1_joint':.1,f'{s}_hand_thumb_2_joint':1.1})
        opened={n:0. for n in closed}
        for f in ['index','middle']:opened[f'{s}_hand_{f}_1_joint']=-.4
        opened[f'{s}_hand_thumb_1_joint']=-.7;opened[f'{s}_hand_thumb_2_joint']=1.5
        cage={**opened,**{n:v for n,v in closed.items() if 'thumb' not in n}}
        idle = 'right'
        self.idle_link = f'/World/Robot/{idle}_hand/{idle}_hand_palm_link'
        self.idle_names = arm_joint_names(idle)
        self.idle_point = np.array([0.4 if idle == 'right' else -0.4, -0.64, 0.95])
        idleq, _ = self.k.solve(self.idle_link, self.idle_point, self.q, self.idle_names, local_point=[0.1, 0, 0], max_nfev=400)
        self.phases = [('prepare','finger',{**opened,**idleq},3.),
            ('ready','move',np.array([-.22,-.46,.99]),3.),
            ('pregrasp','move',b+[0,-.10,.10],3.),('overhead','move',b+[0,0,.10],2.),('approach','move',b,2.),
            ('cage','finger',cage,1.),('close','finger',closed,1.5),('lift','move',b+[0,-.08,.12],2.),
            ('carry','move',b+[0,-.22,.30],2.5),
            ('frame','move',np.zeros(3),4.),('hold','hold',{},3.)]
        if persona != 'B':
            self.phases = [phase for phase in self.phases if phase[0] != 'carry']
        if control == 'noop':
            self.phases = [('noop', 'hold', {}, 2.0)]
        self.index = 0
        self.trajectory = None
        self.phase = 'initial'
        self.tracking_errors = []

    def step(self, obs, dt):
        if self.index == len(self.phases):
            return {'joint_targets_rad': self.q, 'done': True, 'phase': 'complete'}
        name, kind, target, duration = self.phases[self.index]
        self.phase = name
        if self.trajectory is None:
            segments = []
            if name == 'frame':
                from tasks.product_photography.task_logic import reference_state
                if not task_grasped(obs):
                    raise RuntimeError('Camera not lifted before viewpoint transport')
                pose=obs['objects']['camera']
                measured=dict(zip(obs['robot']['joint_names'],obs['robot']['joint_positions_rad']))
                palm=self.k.fk(measured,self.link)
                body_rotation=Rotation.from_quat([*pose['orientation_wxyz'][1:],pose['orientation_wxyz'][0]]).as_matrix()
                relative_rotation=palm[:3,:3].T@body_rotation
                relative_position=palm[:3,:3].T@(np.array(pose['position'])-palm[:3,3])
                goal=reference_state(self.persona)['camera']
                goal_rotation=Rotation.from_quat([*goal['orientation_wxyz'][1:],goal['orientation_wxyz'][0]]).as_matrix()
                candidates=[]
                for roll in [0,45,-45,90,-90,135,-135,180]:
                    desired=goal_rotation@Rotation.from_euler('y',roll,degrees=True).as_matrix()
                    rotation=desired@relative_rotation.T
                    point=np.array(goal['position'])+rotation@(np.array(self.tcp)-relative_position)
                    try:
                        joints,report=self.k.solve(self.link,point,self.q,self.names,local_point=self.tcp,target_rotation=rotation,max_nfev=500)
                        if report['orientation_error_rad']<.05:
                            candidates.append((sum((joints[n]-self.q[n])**2 for n in joints),point,rotation))
                    except ValueError:pass
                if not candidates:raise RuntimeError('No reachable camera viewpoint')
                for _,point,rotation in sorted(candidates,key=lambda c:c[0]):
                    try:
                        segments = self.plan_move(name, point, rotation, duration)
                    except ValueError:
                        continue
                    target,self.rot=point,rotation
                    break
                if not segments:
                    raise RuntimeError('No reachable full camera transport path')
                self.phases[self.index]=(name,kind,target,duration)
            if kind == 'move':
                if not segments:
                    segments = self.plan_move(name, target, self.rot, duration)
            else:
                segments = [JointSegment(name, target, duration, 0.4)]
            self.trajectory = JointTrajectory(self.q, segments, 0.6)
            print('PHASE', name, flush=True)
        action = self.trajectory.step(dt)
        action['phase'] = name
        self.q = action['joint_targets_rad'].copy()
        if action['done']:
            if kind == 'move':
                measured = dict(zip(obs['robot']['joint_names'], obs['robot']['joint_positions_rad']))
                error = float(np.linalg.norm(self.k.fk(measured, self.link, self.tcp) - target))
                self.tracking_errors.append({'phase': name, 'tcp_error_m': error})
                print('TRACKING', name, error, flush=True)
                if error > 0.025:
                    raise ValueError(f'Robot failed to reach {name}: {error}')
            self.index += 1
            self.trajectory = None
        action['done'] = False
        return action

    def plan_move(self, name, target, rotation, duration):
        segments = []
        start = self.k.fk(self.q, self.link)
        p = (start @ np.r_[self.tcp, 1])[:3]
        rv = Rotation.from_matrix(rotation @ start[:3, :3].T).as_rotvec()
        count = max(2, int(np.ceil(np.linalg.norm(np.array(target) - p) / 0.025)), int(np.ceil(np.linalg.norm(rv) / 0.1)))
        q = self.q.copy()
        for f in np.linspace(0, 1, count + 1)[1:]:
            targets, report = self.k.solve(self.link, p + f * (target - p), q, self.names, local_point=self.tcp, target_rotation=Rotation.from_rotvec(f * rv).as_matrix() @ start[:3, :3], position_tolerance=0.004, max_nfev=400)
            if report['orientation_error_rad'] > 0.05:
                raise ValueError(f'Orientation infeasible {name}: {report}')
            q.update(targets)
            idle_targets, _ = self.k.solve(self.idle_link, self.idle_point, q, self.idle_names, local_point=[0.1, 0, 0], max_nfev=400)
            q.update(idle_targets)
            targets.update(idle_targets)
            segments.append(JointSegment(name, targets, duration / count, 0))
        segments[-1].dwell_s = 0.3
        return segments

def create_policy(task):
    return NativeCameraPolicy(task)

def task_grasped(obs):
    return obs.get("runtime",{}).get("camera",{}).get("lifted") is True and obs["runtime"]["camera"]["grasped"] is True
