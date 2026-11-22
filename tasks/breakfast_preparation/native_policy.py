"""Drive-only exact-state G1 diagnostic baseline.

Native muffin and thick-cookie transfer baselines for the shared scene.
No object poses, attachments, geometry or force inputs are authored here.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from tasks.beverage_selection._support.kinematics import USDJointKinematics
from tasks.beverage_selection._support.motion import arm_joint_names, read_joint_positions, JointSegment, JointTrajectory

class NativeBreakfastPolicy:

    def __init__(self, task, control='baseline'):
        if control not in ('baseline', 'wrong_food', 'noop'):
            raise ValueError('Unknown control')
        persona = ('B' if task.persona == 'A' else 'A') if control == 'wrong_food' else task.persona
        import omni.usd
        self.k = USDJointKinematics(omni.usd.get_context().get_stage())
        self.q = read_joint_positions(task.robot)
        self.selected = 'muffin' if persona == 'A' else 'cookie'
        self.side = 'left'
        s = self.side
        self.link = f'/World/Robot/{s}_hand/{s}_hand_palm_link'
        self.tcp = [0.1, -0.065, 0]
        self.names = arm_joint_names(s) + ['waist_yaw_joint', 'waist_pitch_joint', 'waist_roll_joint']
        self.rot = Rotation.from_euler('z', 160 if persona == 'A' else 110, degrees=True).as_matrix() @ Rotation.from_euler('y', 90, degrees=True).as_matrix()
        b = np.array(task.object_state()[self.selected]['position'])
        sign = -1
        closed = {f'{s}_hand_{f}_{i}_joint': sign * 0.9 for f in ['index', 'middle'] for i in [0, 1]}
        closed.update({f'{s}_hand_thumb_0_joint': 0.0, f'{s}_hand_thumb_1_joint': -sign * 0.8, f'{s}_hand_thumb_2_joint': -sign * 0.5})
        opened = {n: 0.0 for n in closed}
        for f in ['index', 'middle']:
            opened[f'{s}_hand_{f}_0_joint'] = sign * 0.6
            opened[f'{s}_hand_{f}_1_joint'] = sign * 1.0
        opened[f'{s}_hand_thumb_1_joint'] = -sign * 0.3
        if self.selected == 'cookie':
            self.rot = Rotation.from_euler('z', 90, degrees=True).as_matrix() @ Rotation.from_euler('x', 90, degrees=True).as_matrix()
            self.tcp = [0.085, -0.085, 0]
            opened = {n: 0.0 for n in closed}
            for f in ['index', 'middle']:
                opened[f'{s}_hand_{f}_1_joint'] = -0.4
                closed[f'{s}_hand_{f}_0_joint'] = -0.9
                closed[f'{s}_hand_{f}_1_joint'] = -0.9
            opened[f'{s}_hand_thumb_0_joint'] = 0.0
            opened[f'{s}_hand_thumb_1_joint'] = -0.7
            opened[f'{s}_hand_thumb_2_joint'] = 1.5
            closed[f'{s}_hand_thumb_1_joint'] = -0.1
            closed[f'{s}_hand_thumb_2_joint'] = 1.1
        idle = 'right'
        self.idle_link = f'/World/Robot/{idle}_hand/{idle}_hand_palm_link'
        self.idle_names = arm_joint_names(idle)
        self.idle_point = np.array([0.4 if idle == 'right' else -0.4, -0.64, 0.95])
        idleq, _ = self.k.solve(self.idle_link, self.idle_point, self.q, self.idle_names, local_point=[0.1, 0, 0], max_nfev=400)
        goal = np.array([0.0, -0.22, b[2] + 0.012])
        if self.selected == 'cookie':
            goal[:2] = [-0.05, -0.19]
        self.phases = [('prepare', 'finger', {**opened, **idleq}, 3.0), ('ready', 'move', np.array([-0.22, -0.46, 0.99]), 3.0), ('pregrasp', 'move', b + [0, -0.1, 0.07], 3.0), ('approach', 'move', b, 2.0), ('close', 'finger', closed, 1.5), ('lift', 'move', b + [0, -0.08, 0.09], 2.0), ('transfer', 'move', goal + [0, 0, 0.09], 3.0), ('lower', 'move', goal + [0, 0, 0.025], 2.0), ('release', 'finger', opened, 1.5), ('withdraw', 'move', goal + [0, 0, 0.2], 2.0), ('settle', 'hold', {}, 2.0)]
        if self.selected == 'cookie':
            self.phases.insert(3, ('overhead', 'move', b + [0, 0, 0.09], 2.0))
            cage = {**opened, **{n: v for n, v in closed.items() if 'thumb' not in n}}
            self.phases.insert(5, ('cage', 'finger', cage, 1.0))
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
            if kind == 'move':
                start = self.k.fk(self.q, self.link)
                p = (start @ np.r_[self.tcp, 1])[:3]
                rv = Rotation.from_matrix(self.rot @ start[:3, :3].T).as_rotvec()
                count = max(2, int(np.ceil(np.linalg.norm(np.array(target) - p) / 0.025)), int(np.ceil(np.linalg.norm(rv) / 0.1)))
                q = self.q.copy()
                for f in np.linspace(0, 1, count + 1)[1:]:
                    targets, report = self.k.solve(self.link, p + f * (target - p), q, self.names, local_point=self.tcp, target_rotation=Rotation.from_rotvec(f * rv).as_matrix() @ start[:3, :3], position_tolerance=0.004, max_nfev=400)
                    if report['orientation_error_rad'] > 0.05:
                        raise ValueError(f'Orientation infeasible {name}: {report}')
                    q.update(targets)
                    if self.selected == 'muffin':
                        idle_targets, _ = self.k.solve(self.idle_link, self.idle_point, q, self.idle_names, local_point=[0.1, 0, 0], max_nfev=400)
                        q.update(idle_targets)
                        targets.update(idle_targets)
                    segments.append(JointSegment(name, targets, duration / count, 0))
                segments[-1].dwell_s = 0.3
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

def create_policy(task):
    return NativeBreakfastPolicy(task)
