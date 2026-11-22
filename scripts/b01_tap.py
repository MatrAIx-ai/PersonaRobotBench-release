"""Physical gate-valve fixture; outlet flow is measured from conserved particle crossings."""
from collections import deque
import numpy as np
from b01_particles import ParticleEnvironment,add_particles
from interaction_scoring import signal

ORIGIN=np.array([.66,0.,.891]);BOTTOM=.90;PLANE=.875


def build(scene,spec):
    end=scene.cartesian(ORIGIN)
    scene.shape(end+'/valve_gate',[-.16,0,0],[.060,.060,.004],(.22,.30,.36))
    half=.06;hole=.007;z=BOTTOM-.003
    for sign in [-1,1]:
        scene.shape(f'/World/Tank/floor_x_{int(sign>0)}',[.5+sign*(half+hole)/2,0,z],[half-hole,.12,.006],(.55,.65,.72))
        scene.shape(f'/World/Tank/floor_y_{int(sign>0)}',[.5,sign*(half+hole)/2,z],[2*hole,half-hole,.006],(.55,.65,.72))
        scene.shape(f'/World/Tank/wall_x_{int(sign>0)}',[.5+sign*.063,0,BOTTOM+.09],[.006,.132,.18],(.55,.65,.72))
        scene.shape(f'/World/Tank/wall_y_{int(sign>0)}',[.5,sign*.063,BOTTOM+.09],[.12,.006,.18],(.55,.65,.72))
    scene.shape('/World/Basin/bottom',[.5,0,.65],[.45,.4,.02],(.65,.70,.72))
    for sign in [-1,1]:
        scene.shape(f'/World/Basin/side_x_{int(sign>0)}',[.5+sign*.22,0,.70],[.012,.40,.10],(.65,.70,.72))
        scene.shape(f'/World/Basin/side_y_{int(sign>0)}',[.5,sign*.195,.70],[.45,.012,.10],(.65,.70,.72))
    spacing=.005
    points=[[.5+x,y,BOTTOM+.006+k*spacing] for x in np.arange(-.05,.0501,spacing)
            for y in np.arange(-.05,.0501,spacing) for k in range(20)]
    add_particles(scene,spec,points,spacing)
    off=spec['task_group']=='turn_off_tap'
    spec.update(checker='tap_flow',scope='AUTHORED_SLIDING_GATE_VALVE_MEASURED_PBD_OUTLET_FLOW',
        initial_joints={'drive_X':.055 if off else 0.},origin=ORIGIN.tolist(),camera_target=[.53,0,.87],
        flow_measurement=dict(plane_z_m=PLANE,half_width_m=.025,rolling_window_s=.5,minimum_reservoir_fraction=.25),
        assumptions=['Authored gravity-fed sliding-gate tap fixture; source faucet and hand grasp not reconstructed',
                     'Robot drive moves a solid valve gate; flow is never inferred from valve angle/position',
                     'Outlet flow is signed particle-volume crossing rate over a 0.5 s window',
                     'Finite reservoir; exhausted-reservoir trials are not evaluable',
                     'Conserved equal-volume PBD water; no calibrated fluid-mechanics claim'])


class TaskEnvironment(ParticleEnvironment):
    skills={'open':'Physically slide the valve gate clear of the outlet, then let flow settle.',
            'close':'Physically slide the gate across the outlet, then let residual drops clear.',
            'observe':'Hold drives and measure outlet flow.', 'done':'End the episode.'}

    def on_reset(self):
        super().on_reset();self.previous_points=None;self.crossings=deque();self.reservoir_fraction=1.

    def measure(self,state):
        points,extra=self.read_particles()
        if self.previous_points is not None:
            old=self.previous_points
            # Interpolate crossing locations, so fast steps do not miss the outlet window.
            down=(old[:,2]>=PLANE)&(points[:,2]<PLANE)
            up=(old[:,2]<PLANE)&(points[:,2]>=PLANE)
            cross=down|up;locations=np.zeros((len(points),2))
            alpha=(PLANE-old[cross,2])/(points[cross,2]-old[cross,2])
            locations[cross]=old[cross,:2]+alpha[:,None]*(points[cross,:2]-old[cross,:2])
            inside=(np.abs(locations-[.5,0.])<.025).all(axis=1)
            count=int((down&inside).sum())-int((up&inside).sum())
            self.crossings.append((self.time,count))
        self.previous_points=points.copy()
        while self.crossings and self.crossings[0][0]<=self.time-.5+1e-10:self.crossings.popleft()
        flow=sum(n for _,n in self.crossings)*self.spec['particle_volume_m3']/.5
        inside=(np.abs(points[:,0]-.5)<.061)&(np.abs(points[:,1])<.061)&(points[:,2]>=BOTTOM-.003)
        self.reservoir_fraction=float(inside.mean())
        return {'outlet_flow':signal(float(flow),'m3/s')},dict(**extra,reservoir_fraction=self.reservoir_fraction,
            signed_crossings_in_window=sum(n for _,n in self.crossings))

    def check(self):
        result,config,data=super().check()
        if self.reservoir_fraction < self.spec['flow_measurement']['minimum_reservoir_fraction']:
            result.update(outcome='NOT_EVALUABLE',reason='Reservoir exhausted; waiting for depletion cannot count as operating the valve')
        return result,config,data

    def execute(self,action):
        common=self.common_action(action)
        if common is not None:return common
        if action['skill'] not in ('open','close'):return dict(status='failed',reason='Unsupported skill')
        q=.055 if action['skill']=='open' else 0.
        self.move(self.targets(drive_X=q),1.2/float(action.get('speed_scale',1.)),action['skill']+'_valve')
        self.move(self.command,2.5,'flow_settle')
        return dict(status='success',measurements=self.frames[-1]['measurements'])

    def reference(self):return ['close' if self.spec['task_group']=='turn_off_tap' else 'open']

    def wrong_action(self):
        self.execute(dict(skill='open' if self.spec['task_group']=='turn_off_tap' else 'close',speed_scale=1.))
