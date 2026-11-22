"""Contact the authored raised slider handles above the work surface."""
import numpy as np
from scripts.mechanism_plan_controller import MechanismPlanController
from scripts.visual_press_controller import press_rotation
from tasks.stamp_press_operation._support.motion import arm_joint_names

class RepairedMechanismController(MechanismPlanController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.parked={s:(self.k.fk(self.q,f'/World/Robot/{s}_hand/{s}_hand_palm_link')@np.r_[self.tcp,1])[:3] for s in ('left','right')}
        self.lifted=set();self.cover_released=False

    def _start(self,item,time_s):
        if item['phase'].endswith('_clearance') and item['phase'] not in self.lifted:
            self.lifted.add(item['phase']);self.queue.insert(0,item)
            link=f"/World/Robot/{item['side']}_hand/{item['side']}_hand_palm_link"
            point=(self.k.fk(self.q,link)@np.r_[self.tcp,1])[:3];point[2]=max(1.10,point[2]+.15)
            item={**item,'phase':item['phase']+'_lift_clearance','point':point,'duration':2.}
        super()._start(item,time_s)
        if self.motion and 'knots' in self.motion:
            active=self.motion['side'];other='left' if active=='right' else 'right'
            names=arm_joint_names(other);link=f'/World/Robot/{other}_hand/{other}_hand_palm_link'
            for knot in self.motion['knots'][1:]:
                target,report=self.k.solve(link,self.parked[other],knot,names,local_point=self.tcp,position_tolerance=.005,max_nfev=160)
                knot.update(target)
            self.motion['names']+=names

    def step(self,observation,dt):
        if self.motion and '_cover_rotate_' in self.motion['phase'] and not self.cover_released:
            goal=next(op['value'] for op in self.plan if op['target']=='cover')
            if observation['state']['cover']['joint_position']<=np.deg2rad(goal)+.012:
                self.cover_released=True;self.queue=[];self.motion=None
                link='/World/Robot/right_hand/right_hand_palm_link';point=(self.k.fk(self.q,link)@np.r_[self.tcp,1])[:3]
                self._move('cover_feedback_release',point+[-.30,0,0],press_rotation([1,0,0]),'right',1.5)
                self._hold('cover_feedback_settle',2.)
        return super().step(observation,dt)

    def _operation(self,state):
        op=self.plan[self.index]
        if op['operation']!='slide':return super()._operation(state)
        name=op['target'];cfg=self.device['fixtures'][name];prefix=f'{self.index}_{name}'
        if cfg['type']!='prismatic':raise ValueError('Not a slider')
        normal=np.eye(3)['XYZ'.index(cfg['axis'])]
        stroke=float(state[name]['joint_position']);delta=op['value']-stroke
        if delta<=0:raise ValueError('Positive travel required')
        # Handle: radius 17 mm, authored center 23 mm above the plate.
        p=np.array(cfg['link_initial_position'])+stroke*normal+[0,0,.028]-.017*normal
        side=self._side(p);rot=press_rotation(normal)
        self._move(prefix+'_clearance',self._staging(side),rot,side,2.)
        self._move(prefix+'_approach',p-.035*normal,rot,side,2.)
        self._move(prefix+'_slide',p+(delta-.001)*normal,rot,side,3.)
        self._hold(prefix+'_hold',.3)
        # Leave the handle sideways before retreating; an axial retreat
        # drags a mask back because the native fingertip surrounds its handle.
        end=p+(delta-.001)*normal
        side_clear=np.array([0,-.10,0]) if cfg['axis']=='X' else np.array([.10,0,0])
        self._move(prefix+'_withdraw',end+side_clear,rot,side,1.5)
        self._move(prefix+'_clear',end+side_clear-normal*.12,rot,side,1.)
        self._hold(prefix+'_settle',.6)
