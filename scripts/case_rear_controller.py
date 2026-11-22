"""Rear approach: push the upper lid surface with the lower native finger."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.clear_mechanism_controller import ClearMechanismController
from scripts.interaction_plan_controller import InteractionPlanController
from scripts.visual_press_controller import press_rotation

class CaseRearController(ClearMechanismController):
    def _move(self,label,point,rotation,side,duration):
        if label.endswith('_clear'):label+='ance'
        return InteractionPlanController._move(self,label,point,rotation,side,duration)

    def _start(self,item,time_s):
        original=self.k.solve
        def contact_ik(*args,**kwargs):
            kwargs['orientation_weight']=.04
            return original(*args,**kwargs)
        self.k.solve=contact_ik
        try:return super()._start(item,time_s)
        finally:self.k.solve=original

    def _operation(self,state):
        op=self.plan[self.index]
        if op['operation']=='slide':
            if abs(state['lid']['joint_position'])>.010:
                raise RuntimeError('Lid remains open; refusing to engage a bolt')
            name=op['target'];cfg=self.device['fixtures'][name];prefix=f'{self.index}_{name}'
            self.tcp=np.array([.175,0,-.0285]);normal=np.array([0,1,0])
            stroke=state[name]['joint_position'];delta=op['value']-stroke
            if delta<=0:raise ValueError('Positive bolt travel required')
            point=np.array(cfg['link_initial_position'])+stroke*normal+[0,0,.028]-.017*normal
            side=self._side(point);rot=press_rotation([0,-1,0])
            approach=point-.018*normal
            self._move(prefix+'_clearance',self._staging(side,1.15),rot,side,2.)
            self._move(prefix+'_above',approach+[0,0,.12],rot,side,1.5)
            self._move(prefix+'_approach',approach,rot,side,1.5)
            end=point+(delta-.001)*normal
            self._move(prefix+'_slide',end,rot,side,2.5)
            self._hold(prefix+'_hold',.4)
            released=end+np.array([0,0,.12])
            self._move(prefix+'_release_vertical',released,rot,side,1.5)
            self._move(prefix+'_withdraw',released+[.08 if point[0]>0 else -.08,0,0],rot,side,1.2)
            self._move(prefix+'_clear',self._staging(side,1.15),rot,side,1.5)
            park={n:v for n,v in self.home.items() if any(token in n for token in ('shoulder','elbow','wrist','waist'))}
            self.queue.append({'phase':prefix+'_park_home','duration':3.,'joints':park})
            self._hold(prefix+'_settle',.8)
            return
        if op['operation']!='rotate':raise ValueError('Unsupported case operation')
        if op['target']!='lid':raise ValueError('Expected case lid')
        self.tcp=np.array([.175,0,-.0285])
        cfg=self.device['fixtures']['lid'];center=np.array(cfg['link_initial_position'])
        start=float(state['lid']['joint_position']);end=math.radians(op['value'])
        prefix=f'{self.index}_lid';side='left';rot=press_rotation([0,-1,0])
        def contact(a,clearance=0):
            return center+Rotation.from_euler('x',a).apply([.22,-.16,.008+clearance])
        def orient(a):
            # Transport the palm frame continuously; press_rotation changes its
            # up-axis near a vertical push and would introduce a wrist roll jump.
            return Rotation.from_euler('x',a-start).as_matrix() @ press_rotation(Rotation.from_euler('x',start).apply([0,0,-1]))
        self._move(prefix+'_clearance',self._staging(side,1.20),rot,side,2.)
        self._move(prefix+'_approach',contact(start,.035),orient(start),side,2.)
        self._move(prefix+'_contact',contact(start),orient(start),side,.7)
        for i,a in enumerate(np.linspace(start,end,25)[1:]):
            self._move(prefix+f'_rotate_{i:02d}',contact(a),orient(a),side,.35)
        self._hold(prefix+'_hold',.8)
        self._move(prefix+'_release',contact(end,.08),orient(end),side,1.2)
        self._move(prefix+'_clear',self._staging(side,1.20),rot,side,2.)
        park={n:v for n,v in self.home.items() if any(token in n for token in ('shoulder','elbow','wrist','waist'))}
        self.queue.append({'phase':prefix+'_park_home','duration':3.,'joints':park})
        self._hold(prefix+'_settle',1.)

