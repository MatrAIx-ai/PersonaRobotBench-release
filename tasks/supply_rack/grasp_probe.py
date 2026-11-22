"""Feedback-driven grasp diagnostic, not a trained persona-aware task solver.

Uses robot geometry and observed carton centers only. Commands articulation
targets; never writes object poses or creates grasp attachments. A failed lift
is released and followed by the next object. Any lift is recorded for review;
there is deliberately no privileged identity-to-goal lookup in this probe.
"""
import json
from pathlib import Path
import numpy as np
from reachability import Model

class Probe:
    def __init__(self,info):
        self.model=Model(json.loads((Path(__file__).parent/'config/robot_kinematics.json').read_text()))
        self.names=info['joint_names'];self.clock=0.;self.index=0;self.events=[];self.phase='initialize';self.stopped=False
    def fingers(self,side,closed):
        out={};sign=-1 if side=='left' else 1
        for n in self.names:
            if n.startswith(side+'_hand_'):
                v=0.
                if closed:
                    if 'index' in n or 'middle' in n:v=sign*1.15
                    elif 'thumb_0' in n:v=.4
                    elif 'thumb_1' in n:v=-sign*.45
                    elif 'thumb_2' in n:v=-sign*1.1
                out[n]=v
        return out
    def plan(self,obs):
        self.name=self.order[self.index];self.origin=np.array(obs['objects'][self.name]['position'])
        options=[self.model.solve(s,self.origin,starts=4) for s in ('left','right')]
        self.solution=min(options,key=lambda r:r['error_m']);self.side=self.solution['side']
        self.approach=self.solution['joint_targets_rad'];self.lift=self.model.solve(self.side,self.origin+[0,0,.15],starts=4)['joint_targets_rad']
        self.start=dict(zip(self.names,obs['robot']['joint_positions_rad']));self.clock=0.;self.phase='reach';self.max_lift=0.
        self.events.append({'object':self.name,'selected_hand':self.side,'position_only_ik_error_m':self.solution['error_m'],'initial_position':self.origin.tolist()})
        print('Grasp probe:',self.name,self.side,'IK error',self.solution['error_m'],flush=True)
    def step(self,obs,dt):
        if self.stopped:return {'done':True}
        if self.phase=='initialize':
            self.home=dict(zip(self.names,obs['robot']['joint_positions_rad']))
            self.order=sorted(obs['objects'],key=lambda n:np.linalg.norm(np.array(obs['objects'][n]['position'])-self.model.base[:3,3]))
            self.plan(obs)
        self.clock+=dt;self.max_lift=max(self.max_lift,float(obs['objects'][self.name]['position'][2]-self.origin[2]))
        t=self.clock
        if t<4:
            self.phase='reach';alpha=min(1,t/3);target={n:self.start[n]+alpha*(v-self.start[n]) for n,v in self.approach.items()};target.update(self.fingers(self.side,False))
        elif t<6:
            self.phase='close';target={**self.approach,**self.fingers(self.side,True)}
        elif t<10:
            self.phase='lift';alpha=min(1,(t-6)/3);target={n:self.approach[n]+alpha*(v-self.approach[n]) for n,v in self.lift.items()};target.update(self.fingers(self.side,True))
        elif t<12:
            self.phase='release';target={**self.lift,**self.fingers(self.side,False)}
        elif t<16:
            self.phase='return';alpha=min(1,(t-12)/3);target={n:self.lift[n]+alpha*(self.home[n]-self.lift[n]) for n in self.lift};target.update(self.fingers(self.side,False))
        else:
            self.events[-1].update(max_observed_lift_m=self.max_lift,final_position=obs['objects'][self.name]['position'],status='lift_candidate_requires_contact_review' if self.max_lift>.05 else 'no_lift')
            self.index+=1
            if self.index==len(self.order):self.stopped=True;self.phase='finished';return {'done':True}
            self.plan(obs);return {}
        return {'joint_targets_rad':target}
    def diagnostics(self):return {'kind':'grasp_probe_only','phase':self.phase,'object':getattr(self,'name',None),'events':self.events,'complete_transport_executed':False}

def create_policy(info):return Probe(info)
