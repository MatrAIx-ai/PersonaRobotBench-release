"""Privileged fixed-layout G1 transfer baseline: joint drives and native contacts.

No object transforms, constraints, or contact declarations are emitted by this
controller. CPU IK establishes reach only; acceptance requires recorded PhysX.
"""
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tasks.beverage_selection._support.kinematics import USDJointKinematics
from tasks.beverage_selection._support.motion import arm_joint_names, read_joint_positions


class TransferPolicy:
    def __init__(self, task, control='baseline', *, strategy=None, grasp_region=None):
        import omni.usd
        if control not in ('baseline', 'wrong_persona', 'noop'):
            raise ValueError('Unknown control')
        self.task = task
        self.k = USDJointKinematics(omni.usd.get_context().get_stage())
        self.q = read_joint_positions(task.robot)
        self.q = {n: float(np.clip(v, self.k.by_name[n].lower, self.k.by_name[n].upper)) for n, v in self.q.items()}
        self.names = arm_joint_names('left') + ['waist_yaw_joint', 'waist_pitch_joint', 'waist_roll_joint']
        self.link = '/World/Robot/left_hand/left_hand_palm_link'
        self.tcp = np.array([.105, -.063, 0.])
        self.rot = Rotation.from_euler('z', 180, degrees=True).as_matrix()
        persona = ('B' if task.persona == 'A' else 'A') if control == 'wrong_persona' else task.persona
        kind = task.config['task_type']
        strategy = strategy or ('slide' if kind == 'lifted_transfer' and persona == 'B' else 'carry')
        self.region = grasp_region or ('handle' if kind == 'cup_grasp' and persona == 'A' else 'body')
        if strategy not in ('carry','slide') or self.region not in ('body','handle'):
            raise ValueError('Unknown transfer strategy or grasp region')
        if kind == 'cup_grasp' and strategy != 'carry' or kind != 'cup_grasp' and self.region != 'body':
            raise ValueError('Unsupported strategy/region for this task')
        self.slide = strategy == 'slide'
        b = np.array(task.config['objects']['container']['initial_position'], dtype=float)
        goal = np.array(task.config['objects']['container']['target_position'], dtype=float)
        # The palm TCP is between the thumb and the two opposing fingers.
        offset = np.array([.100 if self.region == 'handle' else 0., 0., -.010 if self.region == 'handle' else .015])
        if not self.slide and self.region == 'body':
            offset[2] = .010
            offset[0] = -.030
            goal[1] -= .005  # Interior point of the unchanged 2.5 cm goal tolerance.
        b += offset; goal += offset
        self.closed = {f'left_hand_{f}_{i}_joint': v for f, i, v in
                       [('index',0,-.3),('index',1,-.3),('middle',0,-.3),('middle',1,-.3),
                        ('thumb',0,0.),('thumb',1,.32),('thumb',2,0.)]}
        if self.region == 'handle' or self.slide:
            self.closed.update({n:-.9 for n in self.closed if 'index' in n or 'middle' in n})
            self.closed['left_hand_thumb_2_joint'] = .9
        if self.region == 'handle':
            self.tcp = np.array([.09,-.075,0.])
            # Align the palm with the handle's stable pinch transform. The
            # transverse approach twists the cup before it can leave the table.
            self.rot = Rotation.from_euler('z',255,degrees=True).as_matrix()
        elif not self.slide:
            # Pinch across X, leaving the palm behind the rear face. Opening
            # the proximal joints lets the fingertips capture the far face
            # without pushing the object away before the thumb can oppose it.
            self.tcp = np.array([.10,-.075,0.])
            b[0] += .030; goal[0] += .030
            for finger in ('index','middle'):
                self.closed[f'left_hand_{finger}_0_joint'] = 0.
                self.closed[f'left_hand_{finger}_1_joint'] = -1.7 if kind == 'cup_grasp' else -1.2
            if kind == 'cup_grasp':
                self.rot = self.rot @ Rotation.from_euler('x', 105, degrees=True).as_matrix()
                self.closed['left_hand_thumb_1_joint'] = .6
        if self.slide:
            for finger in ('index','middle'):
                self.closed[f'left_hand_{finger}_0_joint'] = -.6
                self.closed[f'left_hand_{finger}_1_joint'] = -.9
            self.closed['left_hand_thumb_1_joint'] = 0.
            self.closed['left_hand_thumb_2_joint'] = 1.5
            # Push on the rear face at a low height. No friction grasp or lift
            # is needed for the user who requests continuous table support.
            b += [.015,-.075,-.005]; goal += [.015,-.075,-.005]
        self.opened = {n: 0. for n in self.closed}
        if self.region == 'handle':
            self.closed['left_hand_thumb_1_joint'] = .5
            self.closed['left_hand_thumb_2_joint'] = .9
        thumb_prepare = {n:v for n,v in self.closed.items() if 'thumb' in n}
        if kind == 'lifted_transfer' and not self.slide:
            # Leave clearance during the side approach; apply thumb preload
            # together with finger closure rather than nudging the box first.
            thumb_prepare['left_hand_thumb_1_joint'] = .2
        elif kind == 'cup_grasp' and self.region == 'body':
            thumb_prepare = dict.fromkeys(thumb_prepare,0.)
            thumb_prepare['left_hand_thumb_1_joint'] = .4
        if self.region == 'handle':
            thumb_prepare['left_hand_thumb_2_joint'] = .4
            # Pre-shape the opposing fingers before the descent. Otherwise
            # the thumb engages first and drags the handle across the table.
            thumb_prepare.update({n: -.5 for n in self.closed if 'index' in n or 'middle' in n})
        self.phases = [('initial', 'hold', .5),
                       ('unfold_outside', 'joints', {'left_shoulder_pitch_joint':.4,
                        'left_shoulder_roll_joint':.16,'left_elbow_joint':.02,
                        'right_shoulder_pitch_joint':.4,'right_shoulder_roll_joint':-.16,
                        'right_elbow_joint':.02,
                        'left_shoulder_yaw_joint':0.,'right_shoulder_yaw_joint':0.,
                        **{n:0. for n in self.q if '_wrist_' in n or n.startswith('waist_')}}, 4.),
                       ('swing_outside', 'joints', {'left_shoulder_roll_joint':1.5,'right_shoulder_roll_joint':-1.5}, 5.1),
                       ('raise_outside', 'joints', {'left_shoulder_pitch_joint':-1.2,
                        'left_shoulder_roll_joint':1.5,'left_elbow_joint':.02,
                        'right_shoulder_pitch_joint':-1.2,'right_shoulder_roll_joint':-1.5,'right_elbow_joint':.02}, 5.),
                       ('ready', 'move', b + [.14, 0, .10], 3.),
                       ('overhead', 'move', b + [0, 0, .10], 3.),
                       ('approach', 'move', b, 3.),
                       ('thumb_prepare', 'fingers', thumb_prepare, 2.),
                       ('close', 'fingers', self.closed, 2.)]
        if self.region == 'handle':
            self.phases[-3:] = [('preform_handle','fingers',thumb_prepare,2.),
                               ('approach','move',b,3.),
                               ('close','fingers',self.closed,2.)]
        if not self.slide and self.region == 'body':
            prepared = dict(thumb_prepare)
            prepared.update({n:0. for n in self.closed if 'index' in n or 'middle' in n})
            if kind == 'cup_grasp':
                prepared.update({f'left_hand_{finger}_1_joint': -1.0 for finger in ('index', 'middle')})
            self.phases[-4:] = [('overhead','move',b+[.08,0,.10],3.),
                ('prepare_wide_grasp','fingers',prepared,2.),
                ('lower_beside','move',b+[.08,0,0],3.),
                ('approach','move',b,3.),
                ('close','fingers',self.closed,2.)]
            if kind == 'cup_grasp':
                # Roll the palm above the rim, keeping the proximal thumb
                # links clear of the handle while the tips pinch the body.
                self.phases[-5:] = [('overhead','move',b+[0,0,.10],3.),
                    ('prepare_body','fingers',prepared,2.),
                    ('approach','move',b,3.),
                    ('close','fingers',self.closed,2.)]
        if self.slide:
            self.phases[-3:] = [('close_before_push','fingers',self.closed,2.),
                               ('approach','move',b,3.)]
            self.phases += [('slide', 'push', goal, 18.)]
        else:
            self.phases += [('lift', 'move', b + [0,0,.10], 3.),
                            ('carry', 'move', goal + [0,0,.10], 10.),
                            ('lower', 'move', goal, 3.)]
        self.phases += [('release', 'fingers', self.opened, 2.),
                        ('withdraw', 'move', goal + [0,0,.10], 3.),
                        ('settle', 'hold', 1.)]
        if control == 'noop':
            self.phases = [('noop', 'hold', 2.)]
        self.index = 0
        self.elapsed = 0.
        self.motion = None
        self.elbow_height = .92
        self.ik_reports = []
        self.phase_history = []

    def _solve(self, point, rot, start):
        lower = np.array([self.k.by_name[n].lower for n in self.names])+1e-5
        upper = np.array([self.k.by_name[n].upper for n in self.names])-1e-5
        q0 = np.clip([start[n] for n in self.names],lower,upper)
        work = start.copy()
        def residual(q):
            work.update(zip(self.names,q))
            pose = self.k.fk(work,self.link)
            elbow = self.k.fk(work,'/World/Robot/left_elbow_link')[:3,3]
            # Keep the elbow/forearm over the tabletop during the approach.
            # Plain pose IK can choose an elbow below the table, which PhysX
            # blocks even though the numerical palm target is reachable.
            return np.r_[(pose@np.r_[self.tcp,1])[:3]-point,
                .12*Rotation.from_matrix(rot@pose[:3,:3].T).as_rotvec(),
                2*max(0.,self.elbow_height-elbow[2]), .001*(q-q0)]
        fit = least_squares(residual,q0,bounds=(lower,upper),max_nfev=250,
                            ftol=1e-9,xtol=1e-9,gtol=1e-9)
        work.update(zip(self.names,fit.x));pose=self.k.fk(work,self.link)
        report={'position_error_m':float(np.linalg.norm((pose@np.r_[self.tcp,1])[:3]-point)),
                'orientation_error_rad':float(np.linalg.norm(Rotation.from_matrix(rot@pose[:3,:3].T).as_rotvec())),
                'elbow_height_m':float(self.k.fk(work,'/World/Robot/left_elbow_link')[2,3])}
        tolerance = .012 if self.task.config['task_type'] == 'cup_grasp' else .008
        if report['position_error_m']>tolerance or report['elbow_height_m']<self.elbow_height-.005:
            raise ValueError(f'No above-table IK pose for {point.tolist()}: {report}')
        return dict(zip(self.names,fit.x)),report

    def _start(self, observation):
        name, kind, *args = self.phases[self.index]
        self.elbow_height = .88 if name == 'lower' else .92
        self.phase_history.append({'phase': name, 'time_s': observation.get('time_s')})
        print('Transfer phase:', name, flush=True)
        if kind == 'hold':
            self.motion = {'kind': kind, 'duration': args[0]}
        elif kind == 'push':
            position = observation['objects']['container']['position']
            self.motion = {'kind':kind,'duration':args[1], 'start_y':position[1],
                           'goal_y':self.task.config['objects']['container']['target_position'][1],
                           'last_update':-1.,'height':position[2]+.010}
        elif kind in ('fingers','joints'):
            duration = args[1]
            if kind == 'joints':
                duration = max(duration,1.875*max(abs(v-self.q[n]) for n,v in args[0].items())/.5)
            self.motion = {'kind':kind, 'target':args[0], 'start':self.q.copy(), 'duration':duration}
        else:
            point = np.asarray(args[0]); start = self.k.fk(self.q, self.link)
            startp = (start @ np.r_[self.tcp,1])[:3]
            if not self.slide and name in ('carry', 'lower'):
                # Correct the measured object-to-hand offset while it is held.
                # Joint tracking and finger compression need not preserve the
                # nominal grasp transform. Move the hand, never the object.
                pose = observation['objects']['container']
                w,x,y,z = pose['orientation_wxyz']
                object_rotation = Rotation.from_quat([x,y,z,w]).as_matrix()
                measured = read_joint_positions(self.task.robot)
                hand = self.k.fk(measured, self.link)
                tcp = (hand @ np.r_[self.tcp,1])[:3]
                correction = object_rotation.T
                if self.region == 'handle':
                    # A small in-tolerance heading preload compensates the
                    # twist released when the handle fingers open on the table.
                    correction = Rotation.from_euler('z', .08).as_matrix() @ correction
                center = np.array(self.task.config['objects']['container']['target_position'], dtype=float)
                if name == 'carry':
                    center += [.015, -.010, .10]
                    if self.region == 'handle':
                        center[0] -= .010
                        center[1] -= .005
                else:
                    # Lower vertically at the achieved horizontal pose. An
                    # extra horizontal correction here would consume support
                    # credit after the object comes within 3 cm of the table.
                    point = startp.copy()
                    clearance = .002 if self.region == 'handle' else .012
                    point[2] += center[2]+clearance-pose['position'][2]
                    self.rot = start[:3,:3].copy()
                if name == 'carry':
                    point = center + correction @ (tcp - np.asarray(pose['position']))
                    self.rot = correction @ hand[:3,:3]
            rv = Rotation.from_matrix(self.rot @ start[:3,:3].T).as_rotvec()
            count = max(2, math.ceil(np.linalg.norm(point-startp)/.015), math.ceil(np.linalg.norm(rv)/.06))
            knots = [self.q.copy()]; work = self.q.copy(); reports = []
            for f in np.linspace(0,1,count+1)[1:]:
                target, report = self._solve(startp+f*(point-startp),
                    Rotation.from_rotvec(f*rv).as_matrix()@start[:3,:3],work)
                work.update(target); knots.append(work.copy()); reports.append(report)
            weights = np.array([max(abs(b[n]-a[n]) for n in self.names) for a,b in zip(knots,knots[1:])])
            cumulative = np.r_[0,np.cumsum(np.maximum(weights,1e-9))]
            duration = max(args[1], 1.875*cumulative[-1]/.5)
            cumulative /= cumulative[-1]
            self.motion = {'kind':kind, 'knots':knots, 'cumulative':cumulative, 'duration':duration}
            self.ik_reports.append({'phase':name,'target_tcp_m':point.tolist(), 'duration_s':duration,
                'max_position_error_m':max(r['position_error_m'] for r in reports),
                'max_orientation_error_rad':max(r['orientation_error_rad'] for r in reports)})
        self.elapsed = 0.

    def step(self, observation, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Positive finite timestep required')
        if self.index >= len(self.phases):
            return {'joint_targets_rad':self.q.copy(),'done':True}
        if self.motion is None:
            self._start(observation)
        m = self.motion; t = min(1., self.elapsed/m['duration']); f = 10*t**3-15*t**4+6*t**5
        if m['kind'] in ('fingers','joints'):
            self.q.update({n:m['start'][n]+f*(v-m['start'][n]) for n,v in m['target'].items()})
        elif m['kind'] == 'move':
            c=m['cumulative'];knots=m['knots'];i=min(len(knots)-2,max(0,int(np.searchsorted(c,f,side='right')-1)))
            blend=(f-c[i])/(c[i+1]-c[i])
            self.q.update({n:knots[i][n]+blend*(knots[i+1][n]-knots[i][n]) for n in self.names})
        elif m['kind'] == 'push' and self.elapsed-m['last_update'] >= 1/30.-1e-9:
            pose = observation['objects']['container']
            p = pose['position']; w,x,y,z = pose['orientation_wxyz']
            yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            desired_y = m['start_y']+f*(m['goal_y']-m['start_y'])
            # Center the two pushing fingertips on the measured rear face.
            # A small lateral offset opposes yaw rather than letting a tiny
            # initial imbalance accumulate during a long open-loop push.
            point = np.array([p[0]+.05*math.sin(yaw)+.01654-np.clip(.06*yaw,-.02,.02),
                min(desired_y,p[1]+.004)-.06293,m['height']])
            target,report = self._solve(point,self.rot,self.q)
            self.q.update({n:self.q[n]+float(np.clip(target[n]-self.q[n],-.5/30.,.5/30.)) for n in self.names})
            m['last_update'] = self.elapsed
        phase = self.phases[self.index][0]
        self.elapsed += dt
        if self.elapsed >= m['duration']+.5:
            self.index += 1; self.motion = None
        return {'joint_targets_rad':self.q.copy(),'done':False,'phase':phase}
