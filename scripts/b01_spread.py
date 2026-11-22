"""Confined doctor-blade spreading of conserved PBD jelly on an authored bread patch."""
import numpy as np
from b01_particles import ParticleEnvironment,add_particles
from components_spread_clean_metrics import spreading,SPREAD
from interaction_scoring import signal

ORIGIN=np.array([.5,0.,.94]);TOP=.78


def build(scene,spec):
    end=scene.cartesian(ORIGIN);tool='/World/Robot/Spreader'
    scene.body(tool,ORIGIN,.10)
    scene.joint('blade_yaw',end,tool,'Z',-180.,180.,stiffness=500.,damping=30.,force=10.,revolute=True)
    scene.shape(tool+'/blade',[0,0,0],[.010,.124,.012],(.72,.76,.8))
    scene.shape('/World/Bread',[.5,0,TOP-.012],[.13,.13,.024],(.80,.68,.45))
    scene.shape('/World/Board',[.5,0,TOP-.032],[.30,.30,.04],(.50,.34,.20))
    retainer='/World/Robot/Retainer';retainer_position=np.array([.5,0,TOP+.025])
    scene.body(retainer,retainer_position,.15)
    scene.joint('retainer_lift','/World/Robot/base',retainer,'Z',0.,.24,offset0=retainer_position-ORIGIN)
    for side in [-1,1]:
        scene.shape(retainer+f'/x_{int(side>0)}',[side*.020,0,0],[.006,.110,.050],(.25,.50,.3))
        scene.shape(retainer+f'/y_{int(side>0)}',[0,side*.052,0],[.034,.006,.050],(.25,.50,.3))
    for side in [-1,1]:
        scene.shape(f'/World/Retainer/x_{int(side>0)}',[.5+side*.068,0,TOP+.02],[.006,.142,.04],(.35,.45,.47))
        scene.shape(f'/World/Retainer/y_{int(side>0)}',[.5,side*.068,TOP+.02],[.13,.006,.04],(.35,.45,.47))
    points=[[.5-.01425+i*.0015,-.03675+j*.0015,TOP+.0015+k*.0015] for k in range(12) for j in range(50) for i in range(20)]
    # Match rest spacing to the assigned particle volume/density. Reusing the
    # coarser source spacing overstates the incompressible bulk volume.
    spacing=(45e-6/len(points))**(1/3)
    add_particles(scene,spec,points,spacing,volume_per_particle_m3=45e-6/len(points),
                  viscosity=50.,cohesion=.03,surface_tension=.0074,friction=.5,adhesion=.1,color=(.48,.04,.17))
    spec.update(checker='food_spreading',scope='AUTHORED_CONFINED_DOCTOR_BLADE_PBD_JELLY',origin=ORIGIN.tolist(),
        camera_target=[.5,0,.80],measurement_model=SPREAD,tool_gap_m=.0025,control_horizon_s=60.,
        assumptions=['Clamped 13 cm bread patch with physical perimeter workholding; original bread/jar/grasp not reconstructed',
                     '45 mL narrow jelly dollop held by an initially closed physical retainer; jar retrieval excluded',
                     'The robot must lift the retainer; release-only is a negative control',
                     'Robot drives translate and rotate a rigid doctor blade; no particle position writes or deletion',
                     'Coverage and volume-conserving thickness use the existing fixed spatial measurement model',
                     'Authored PBD rheology is uncalibrated; this is a coarse material fixture'])


class TaskEnvironment(ParticleEnvironment):
    skills={'release':'Lift the initial mechanical dollop retainer before any spreading stroke.',
            'sweep_right':'Sweep the blade from left to right at the physical coating gap.',
            'sweep_left':'Sweep right to left.', 'sweep_forward':'Rotate the blade and sweep back to front.',
            'sweep_back':'Rotate the blade and sweep front to back.',
            'observe':'Hold drives and inspect measured coverage and thickness.', 'done':'End the episode.'}

    def measure(self,state):
        points,extra=self.read_particles()
        metrics=spreading(points,[.5,0.],TOP,self.spec['particle_volume_m3'])
        values={'coverage_fraction':metrics['coverage_fraction'],'thickness_cv':metrics['thickness_cv'],'substance_id':'jelly'}
        return {k:signal(v,'1') for k,v in values.items()},dict(**extra,material_metrics=metrics)

    def execute(self,action):
        result=self.common_action(action)
        if result is not None:return result
        skill=action['skill'];speed=float(action.get('speed_scale',1.))
        if skill not in self.skills:return dict(status='failed',reason='Unsupported skill')
        if skill=='release':
            self.move(self.targets(retainer_lift=.22),2./speed,'release_retainer')
            self.move(self.command,1.,'settle_after_release')
            return dict(status='success',measurements=self.frames[-1]['measurements'])
        if self.command[self.names.index('retainer_lift')]<.1:
            return dict(status='failed',reason='Lift the physical initial retainer before spreading')
        cross=skill in ('sweep_forward','sweep_back');reverse=skill in ('sweep_left','sweep_back')
        start,end=(.059,-.059) if reverse else (-.059,.059)
        self.move(self.targets(drive_Z=0.),.5/speed,'retract')
        self.move(self.targets(drive_X=0. if cross else start,drive_Y=start if cross else 0.,
                               blade_yaw=np.pi/2 if cross else 0.),1./speed,'align')
        self.move(self.targets(drive_Z=TOP+self.spec['tool_gap_m']+.006-ORIGIN[2]),1./speed,'contact')
        self.move(self.targets(**{'drive_Y' if cross else 'drive_X':end}),4./speed,skill)
        self.move(self.targets(drive_Z=0.),.8/speed,'release')
        self.move(self.command,1.,'settle')
        return dict(status='success',measurements=self.frames[-1]['measurements'])

    def reference(self):return ['release','sweep_right','sweep_forward','sweep_left','sweep_back']

    def wrong_action(self):
        self.execute(dict(skill='release',speed_scale=1.))
        self.move(self.command,60.,'release_only_without_blade_contact')
