"""Joint-only mechanism control using the lower native fingertip as TCP.

Geometry and measured passive-joint state guide execution. The controller
receives a selected operation plan, never a persona or evaluator result.
"""
import numpy as np
from scripts.interaction_plan_controller import InteractionPlanController
from scripts.visual_press_controller import press_rotation


class ClearMechanismController(InteractionPlanController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.tcp=np.array([.175,0.,-.0285])
        self.cover_released=False
        self.home=self.q.copy()
        self.metadata['tcp_local_m']=self.tcp.tolist()

    def _start(self,item,time_s):
        original=self.k.solve
        def bounded(*args,**kwargs):
            bounds=dict(kwargs.get('joint_bounds') or {})
            for side in ('left','right'):
                bounds[side+'_wrist_pitch_joint']=(-1.45,1.45)
            kwargs.update(joint_bounds=bounds,max_nfev=600)
            return original(*args,**kwargs)
        self.k.solve=bounded
        try:return super()._start(item,time_s)
        finally:self.k.solve=original

    def _move(self,label,point,rotation,side,duration):
        if label.endswith('_clear'):label+='ance'
        point=np.array(point,dtype=float)
        rotation=press_rotation(self.k.root_pose[:3,0])
        if '_cover_' in label and not label.endswith(('_clearance','_clear')):
            point[0]-=.18
        super()._move(label,point,rotation,side,duration)

    def step(self,observation,dt):
        if self.motion and '_cover_rotate_' in self.motion['phase'] and not self.cover_released:
            goal=next(op['value'] for op in self.plan if op['target']=='cover')
            if observation['state']['cover']['joint_position']<=np.deg2rad(goal)+.012:
                self.cover_released=True;self.queue=[];self.motion=None
                point=self.k.fk(self.q,'/World/Robot/right_hand/right_hand_palm_link',self.tcp)
                self._move('cover_feedback_release',point+[-.30,0,0],press_rotation([1,0,0]),'right',1.5)
                self._hold('cover_feedback_settle',2.)
        return super().step(observation,dt)

    def _operation(self,state):
        op=self.plan[self.index]
        self.tcp=np.array([.175,0.,-.0285 if op['operation']=='slide' else 0.])
        if op['operation']!='slide':
            super()._operation(state)
            if op['target']=='cover':
                i=next(i for i,item in enumerate(self.queue) if item['phase'].endswith('_cover_approach'))
                item=self.queue[i]
                point=item['point'].copy();point[0]=-.43
                self.queue.insert(i,{**item,'phase':item['phase']+'_side_entry','point':point,'duration':2.})
            return
        name=op['target'];cfg=self.device['fixtures'][name];prefix=f'{self.index}_{name}'
        if cfg['type']!='prismatic':raise ValueError('Not a slider')
        normal=np.eye(3)['XYZ'.index(cfg['axis'])]
        stroke=float(state[name]['joint_position']);delta=op['value']-stroke
        if delta<=0:raise ValueError('Positive travel required')
        p=np.array(cfg['link_initial_position'])+stroke*normal+[0,0,.028]-.017*normal
        side=self._side(p);rot=press_rotation(normal)
        self._move(prefix+'_clearance',self._staging(side),rot,side,2.)
        self._move(prefix+'_approach',p-.035*normal,rot,side,2.)
        self._move(prefix+'_slide',p+(delta-.001)*normal,rot,side,3.)
        self._hold(prefix+'_hold',.3)
        end=p+(delta-.001)*normal
        side_clear=np.array([0,.10 if side=='left' else -.10,0]) if cfg['axis']=='X' else np.array([.10,0,0])
        self._move(prefix+'_withdraw',end+side_clear,rot,side,1.5)
        outside=end+side_clear
        outside['XYZ'.index(cfg['axis'])]=p['XYZ'.index(cfg['axis'])]-.15
        self._move(prefix+'_backout',outside,rot,side,2.)
        self._move(prefix+'_clear',self._staging(side),rot,side,1.5)
        park={n:v for n,v in self.home.items() if any(token in n for token in ('shoulder','elbow','wrist','waist'))}
        self.queue.append({'phase':prefix+'_park_home','duration':3.,'joints':park})
        self._hold(prefix+'_settle',.6)
