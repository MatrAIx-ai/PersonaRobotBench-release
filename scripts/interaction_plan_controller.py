"""Calibrated contact trajectories for model-selected tabletop interactions.

Only robot joint targets are emitted. Geometry comes from authored mechanism
dimensions and measured state. No persona, target configuration, object-pose
writes, passive-joint drives, grasp attachments or injected contacts are used.
"""
import copy,math
import numpy as np
from scipy.spatial.transform import Rotation
from tasks.stamp_press_operation._support.kinematics import USDJointKinematics
from tasks.stamp_press_operation._support.motion import arm_joint_names,read_joint_positions
from scripts.visual_press_controller import press_rotation

class InteractionPlanController:
    def __init__(self,stage,robot,device_config,action):
        self.robot=robot;self.k=USDJointKinematics(stage);self.q=read_joint_positions(robot)
        # PhysX home settling may leave passive fingers a few microradians
        # outside a limit. Commands, unlike measurements, must lie inside it.
        self.q={n:float(np.clip(v,self.k.by_name[n].lower+1e-6,self.k.by_name[n].upper-1e-6)) for n,v in self.q.items()}
        self.device={key:copy.deepcopy(device_config[key]) for key in ('kind','objects','fixtures')}
        self.plan=copy.deepcopy(action['plan']);self.queue=[];self.motion=None;self.elapsed=0.;self.done=False
        self.index=0;self.tcp=np.array([.175,0,0.]);self.speed=.8
        self.metadata={'skill':'model_selected_calibrated_contact_plan','model_plan':self.plan,
            'geometry_source':'Authored dimensions and measured simulator state; no persona or private goal input',
            'actuation':'Named G1 joint drives only; no passive-joint or object pose writes',
            'ik_reports':[],'phase_history':[]}
        for op in self.plan:
            if op['target'] not in self.device['objects'] and op['target'] not in self.device['fixtures']:
                raise ValueError('Target absent from this device')
        if self.device['kind']=='domino':
            self.queue=[{'phase':'park_spread_arms','duration':2.,'joints':{
                'left_shoulder_roll_joint':.5,'right_shoulder_roll_joint':-.5}},
                {'phase':'park_fold_back','duration':2.,'joints':{
                'left_shoulder_pitch_joint':.9,'right_shoulder_pitch_joint':.9}},
                {'phase':'park_clear_table','duration':2.,'joints':{
                'left_elbow_joint':.05,'right_elbow_joint':.05}},
                {'phase':'park_release_hips','duration':2.,'joints':{
                'left_shoulder_pitch_joint':.4,'right_shoulder_pitch_joint':.4}}]

    def _move(self,label,point,rotation,side,duration):
        self.queue.append({'phase':label,'point':np.asarray(point,dtype=float),'rotation':np.asarray(rotation,dtype=float),'side':side,'duration':duration})
    def _hold(self,label,duration):self.queue.append({'phase':label,'duration':duration})
    def _side(self,point):
        local=self.k.root_pose[:3,:3].T@(np.asarray(point)-self.k.root_pose[:3,3])
        return 'left' if local[1]>.04 else 'right'
    def _staging(self,side,height=1.10):
        p=self.k.root_pose@np.array([.23,.23 if side=='left' else -.23,0,1.])
        p[2]=height
        return p[:3]

    def _operation(self,state):
        op=self.plan[self.index];name=op['target'];kind=self.device['kind'];prefix=f'{self.index}_{name}'
        if kind=='domino':
            if op['operation']!='push' or name not in ('d0_0','d1_0','d2_0') or not .02<=op['value']<=.06:raise ValueError('Only the first domino may be tipped')
            cfg=self.device['objects'][name];p=np.array(state[name]['position']);p[1]-=cfg['size'][1]/2;p[2]+=.025
            side='left' if p[0]<-.04 else 'right';rot=press_rotation([0,1,0])
            self._move(prefix+'_clearance',[p[0],-.40,1.05],rot,side,2.)
            self._move(prefix+'_approach',p+[0,-.035,0],rot,side,1.8)
            self._move(prefix+'_tip',p+[0,op['value'],0],rot,side,.7)
            self._move(prefix+'_withdraw',p+[0,-.08,0],rot,side,.8)
            self._move(prefix+'_clear',p+[0,-.08,.15],rot,side,1.)
            self._hold(prefix+'_cascade_settle',3.)
        elif op['operation']=='slide':
            cfg=self.device['fixtures'][name]
            if cfg['type']!='prismatic':raise ValueError('Not a slider')
            axis='XYZ'.index(cfg['axis']);normal=np.eye(3)[axis]
            stroke=float(state[name]['joint_position']);delta=op['value']-stroke
            if delta<=0:raise ValueError('This calibrated skill supports positive slider travel only')
            p=np.array(cfg['link_initial_position'])+stroke*normal
            p-=normal*cfg['size'][axis]/2
            side=self._side(p);rot=press_rotation(normal)
            self._move(prefix+'_clearance',self._staging(side),rot,side,2.)
            self._move(prefix+'_approach',p-.035*normal,rot,side,2.)
            self._move(prefix+'_slide',p+(delta-.001)*normal,rot,side,3.)
            self._hold(prefix+'_hold',.25)
            self._move(prefix+'_withdraw',p+(delta-.045)*normal,rot,side,1.)
            self._move(prefix+'_clear',p+(delta-.045)*normal+[0,0,.16],rot,side,1.)
            self._hold(prefix+'_settle',.6)
        elif op['operation']=='rotate':
            cfg=self.device['fixtures'][name]
            if cfg['type']!='revolute' or cfg['axis']!='X':raise ValueError('Only X-hinged panels supported')
            start=float(state[name]['joint_position']);end=math.radians(op['value'])
            center=np.array(cfg['link_initial_position']);radius=.27 if name=='lid' else .33
            face=1 if end>start else -1
            side='right';thickness=cfg['size'][2]/2
            def contact(a,clearance=0):
                r=Rotation.from_euler('x',a).as_matrix()
                point=center+r@np.array([.09,-radius,face*(thickness-.001+clearance)])
                return point,press_rotation(r@np.array([0,0,-face]))
            p,rot=contact(start,.04)
            self._move(prefix+'_clearance',self._staging(side,max(1.13,p[2]+.12)),rot,side,2.)
            self._move(prefix+'_approach',p,rot,side,2.)
            p,rot=contact(start);self._move(prefix+'_contact',p,rot,side,.6)
            count=max(2,math.ceil(abs(end-start)/.10))
            for i,a in enumerate(np.linspace(start,end,count+1)[1:]):
                p,rot=contact(a);self._move(prefix+f'_rotate_{i:02d}',p,rot,side,.18)
            self._hold(prefix+'_hold',.3)
            p,rot=contact(end,.05);self._move(prefix+'_release',p,rot,side,.9)
            self._move(prefix+'_clear',self._staging(side,max(1.13,p[2]+.12)),rot,side,1.5)
            self._hold(prefix+'_settle',.8)
        else:raise ValueError('Unsupported operation for this scene')

    def _start(self,item,time_s):
        self.metadata['phase_history'].append({'phase':item['phase'],'time_s':time_s})
        if 'joints' in item:
            duration=max(item['duration'],1.875*max(abs(v-self.q[n]) for n,v in item['joints'].items())/self.speed)
            self.motion={**item,'start':self.q.copy(),'duration':duration};self.elapsed=0.;return
        if 'point' not in item:self.motion=item;self.elapsed=0.;return
        side=item['side'];link=f'/World/Robot/{side}_hand/{side}_hand_palm_link'
        names=arm_joint_names(side)+['waist_pitch_joint','waist_yaw_joint','waist_roll_joint']
        start=self.k.fk(self.q,link);point=(start@np.r_[self.tcp,1])[:3]
        rv=Rotation.from_matrix(item['rotation']@start[:3,:3].T).as_rotvec()
        count=max(1,math.ceil(np.linalg.norm(item['point']-point)/.018),math.ceil(np.linalg.norm(rv)/.08))
        bounds={f'{side}_shoulder_roll_joint':(.12,2.2) if side=='left' else (-2.2,-.12),f'{side}_wrist_yaw_joint':(-1.5,1.5),
                'waist_pitch_joint':(-.52,.52),'waist_roll_joint':(-.35,.35),'waist_yaw_joint':(-.45,.45)}
        knots=[self.q.copy()];work=self.q.copy();reports=[]
        for f in np.linspace(0,1,count+1)[1:]:
            goal=point+f*(item['point']-point);rot=Rotation.from_rotvec(f*rv).as_matrix()@start[:3,:3]
            # Raise clear of the work surface before requiring a contact
            # orientation; rotating the low hanging hand while lifting can
            # force an unnecessary wrist-limit excursion.
            desired=None if item['phase'].endswith('_clearance') else rot
            target,report=self.k.solve(link,goal,work,names,local_point=self.tcp,target_rotation=desired,orientation_weight=.07,position_tolerance=.004,joint_bounds=bounds,max_nfev=220)
            if report['orientation_error_rad'] is not None and report['orientation_error_rad']>.25:raise ValueError('Contact orientation unreachable')
            work.update(target);knots.append(work.copy());reports.append(report)
        lengths=np.maximum([max(abs(b[n]-a[n]) for n in names) for a,b in zip(knots,knots[1:])],1e-9)
        cumulative=np.r_[0,np.cumsum(lengths)];duration=max(item['duration'],1.875*cumulative[-1]/self.speed);cumulative/=cumulative[-1]
        self.metadata['ik_reports'].append({'phase':item['phase'],'point':item['point'].tolist(),'side':side,'duration':duration,
            'max_position_error_m':max(r['position_error_m'] for r in reports),'max_orientation_error_rad':max(r['orientation_error_rad'] or 0 for r in reports),
            'orientation_constrained':not item['phase'].endswith('_clearance')})
        self.motion={**item,'duration':duration,'knots':knots,'progress':cumulative,'names':names};self.elapsed=0.

    def step(self,observation,dt):
        if self.done:return {'joint_targets_rad':self.q.copy(),'done':True,'phase':'complete'}
        if self.motion is None:
            if not self.queue:
                if self.index>=len(self.plan):self.done=True;return {'joint_targets_rad':self.q.copy(),'done':True,'phase':'complete'}
                self._operation(observation['state']);self.index+=1
            self._start(self.queue.pop(0),observation['time_s'])
        m=self.motion;self.elapsed+=dt;t=min(1.,self.elapsed/m['duration']);f=10*t**3-15*t**4+6*t**5
        if 'knots' in m:
            i=min(len(m['knots'])-2,max(0,int(np.searchsorted(m['progress'],f,side='right')-1)))
            blend=(f-m['progress'][i])/(m['progress'][i+1]-m['progress'][i]);a,b=m['knots'][i:i+2]
            self.q.update({n:a[n]+blend*(b[n]-a[n]) for n in m['names']})
        elif 'joints' in m:
            self.q.update({n:m['start'][n]+f*(v-m['start'][n]) for n,v in m['joints'].items()})
        phase=m['phase']
        if t>=1:self.motion=None
        return {'joint_targets_rad':self.q.copy(),'done':False,'phase':phase}
