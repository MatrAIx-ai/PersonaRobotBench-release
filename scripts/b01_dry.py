"""Rigid palm/pad surrogate: water removal measured from conserved PBD droplets."""
import numpy as np
from b01_particles import ParticleEnvironment,add_particles
from interaction_scoring import signal

ORIGIN=np.array([.5,0.,.92]);TOP=.78


def build(scene,spec):
    end=scene.cartesian(ORIGIN)
    scene.shape(end+'/pad',[0,0,0],[.020,.090,.010],(.15,.58,.67))
    scene.shape('/World/Palm/base',[.5,0,TOP-.006],[.076,.096,.012],(.68,.48,.35))
    for sign in [-1,1]:
        scene.shape(f'/World/Palm/rim_y_{int(sign>0)}',[.5,sign*.047,TOP+.001],[.076,.004,.002],(.68,.48,.35))
    for i in range(4):scene.shape(f'/World/Palm/finger_{i}',[.473+i*.018,.072,TOP-.006],[.014,.05,.012],(.68,.48,.35))
    scene.shape('/World/Collector',[.5,0,.70],[.40,.40,.02],(.46,.52,.58))
    spacing=.001
    points=[[.5+x,y,TOP+.0008+k*spacing] for x in np.arange(-.0195,.020,spacing)
            for y in np.arange(-.0195,.020,spacing) if x*x+y*y<.020**2 for k in range(2)]
    add_particles(scene,spec,points,spacing,cohesion=.03,surface_tension=.0074)
    spec.update(checker='hand_dryness',scope='AUTHORED_RIGID_PALM_PAD_PBD_WATER_REMOVAL',
        origin=ORIGIN.tolist(),camera_target=[.5,.02,.81],palm_half_extents_m=[.038,.048],control_horizon_s=20.,
        assumptions=['Fixed rigid palm surrogate with side guides and a rigid squeegee pad; no source hand, towel absorption or cloth simulation',
                     'Surface water mass comes from conserved equal-mass particles over the complete palm footprint',
                     'Water above the palm remains counted at any height, preventing an airborne-pile shortcut',
                     'Removed particles remain in the scene/collector; no deletion or commanded particle motion'])


class TaskEnvironment(ParticleEnvironment):
    skills={'wipe_right':'Sweep the pad from left to right inside the palm, pushing water over its edge.',
            'wipe_left':'Sweep from right to left.', 'observe':'Hold and inspect residual water mass.', 'done':'End the episode.'}

    def measure(self,state):
        points,extra=self.read_particles()
        retained=(np.abs(points[:,0]-.5)<=.038)&(np.abs(points[:,1])<=.048)&(points[:,2]>=TOP-.0006)
        mass=float(retained.sum()*self.spec['particle_mass_kg'])
        return {'surface_water_mass':signal(mass,'kg')},dict(**extra,retained_water_particles=int(retained.sum()),
            total_water_mass_kg=self.spec['particle_count']*self.spec['particle_mass_kg'])

    def execute(self,action):
        result=self.common_action(action)
        if result is not None:return result
        if action['skill'] not in ('wipe_right','wipe_left'):return dict(status='failed',reason='Unsupported skill')
        start,end=(-.055,.055) if action['skill']=='wipe_right' else (.055,-.055)
        speed=float(action.get('speed_scale',1.))
        self.move(self.targets(drive_Z=0.),.4/speed,'retract')
        self.move(self.targets(drive_X=start),.6/speed,'align')
        # Leave clearance for measured drive sag while keeping the gap below
        # the two particle rest offsets, so a water layer cannot slip under.
        self.move(self.targets(drive_Z=TOP+.00545-ORIGIN[2]),1./speed,'engage_pad')
        self.move(self.targets(drive_X=end),5./speed,action['skill'])
        self.move(self.command,1.,'drain_at_edge')
        self.move(self.targets(drive_Z=0.),.8/speed,'retract')
        # Withdraw the loaded pad beyond the hand footprint before evaluating
        # residual hand water; water carried above the palm remains counted.
        self.move(self.targets(drive_X=.11 if action['skill']=='wipe_right' else -.11),2./speed,'withdraw_loaded_pad')
        self.move(self.command,1.5,'settle')
        return dict(status='success',measurements=self.frames[-1]['measurements'])

    def reference(self):return ['wipe_right']

    def wrong_action(self):self.move(self.targets(drive_X=.03),20.,'motion_above_palm_without_contact')
