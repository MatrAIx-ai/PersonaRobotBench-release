"""Mounted pitcher pours conserved PBD water into a fixed receiving glass."""
import copy
import numpy as np
from b01_particles import ParticleEnvironment,add_particles,vessel
from pour_water_scoring import quantities
from interaction_scoring import signal

ORIGIN=np.array([.43,0.,1.09]);PITCHER='/World/Robot/Pitcher';CUP='/World/Glass'


def build(scene,spec):
    end=scene.cartesian(ORIGIN)
    position=ORIGIN+[0,0,-.08]
    pitcher=vessel(scene,PITCHER,position,.034,.10,(.45,.65,.74),robot_parent=(end,ORIGIN))
    glass=vessel(scene,CUP,[.535,0,.76],.060,.12,(.75,.80,.83))
    # Keep the table below the 16 mm glass base; overlapping a fixed vessel
    # with its support creates opposing constraints and corrupts fluid contact.
    scene.shape('/World/Table',[.5,0,.713],[.6,.45,.06],(.43,.30,.20))
    spacing=.005
    points=[position+[x,y,.006+k*spacing] for x in np.arange(-.0275,.028,spacing)
            for y in np.arange(-.0275,.028,spacing) if x*x+y*y<.028**2 for k in range(12)]
    add_particles(scene,spec,points,spacing)
    spec.update(checker='water_transfer',scope='AUTHORED_MOUNTED_PITCHER_PBD_WATER_TRANSFER',origin=ORIGIN.tolist(),camera_target=[.5,0,.90],
        water_model=dict(particle_count=len(points),particle_volume_ml=spec['particle_volume_m3']*1e6,
            initial_amount_ml=len(points)*spec['particle_volume_m3']*1e6,vessels={'pitcher':pitcher,'receiving_cup':glass}),
        assumptions=['Hollow authored vessels and fixed receiving glass; no recovered source geometry or grasp',
                     'Pitcher tilt uses a physical robot joint; water moves only through PBD dynamics',
                     'Conserved equal-volume particles; quantities come from measured positions and vessel poses',
                     'Coarse uncalibrated water model; no real-fluid calibration claim'])


class TaskEnvironment(ParticleEnvironment):
    skills={'pour':'Tilt mounted pitcher to 120 degrees, hold, return upright and settle.',
            'observe':'Hold and inspect conserved water volumes.', 'done':'End the episode.'}

    def measure(self,state):
        points,extra=self.read_particles()
        poses={'pitcher':(state[PITCHER]['position'],state[PITCHER]['quaternion']),
               'receiving_cup':(state[CUP]['position'],state[CUP]['quaternion'])}
        q=quantities(points,poses,self.spec['water_model'])
        values={'cup_volume':(q['receiving_cup'],'ml'),'pitcher_volume':(q['pitcher'],'ml'),
                'spill_volume':(q['spill_volume'],'ml'),'cup_speed':(float(np.linalg.norm(state[CUP]['velocity'][:3])),'m/s')}
        owners={'cup_volume':'receiving_cup','cup_speed':'receiving_cup','pitcher_volume':'pitcher','spill_volume':'water_inventory'}
        return {k:{**signal(v,u),'entity_id':owners[k]} for k,(v,u) in values.items()},dict(**extra,water_quantities_ml=q)

    def check(self):
        from interaction_scoring import score
        config=copy.deepcopy(self.spec['config']);rules=config['target_rules']['_unassigned']
        config['target_rules']={'receiving_cup':{k:rules[k] for k in ['cup_volume','cup_speed']},
                                'pitcher':{'pitcher_volume':rules['pitcher_volume']},
                                'water_inventory':{'spill_volume':rules['spill_volume']}}
        result,bound,data=score(self.spec,config,self.initial,self.frames)
        initial=self.initial['measurements'];epsilon=self.spec['water_model']['particle_volume_ml']+1e-8
        if (initial['cup_volume']['value']>epsilon or initial['spill_volume']['value']>epsilon
                or abs(initial['pitcher_volume']['value']-self.spec['water_model']['initial_amount_ml'])>epsilon):
            result.update(outcome='NOT_EVALUABLE',reason='Initial fixture requires full pitcher, empty glass and negligible spill')
        return result,bound,data

    def execute(self,action):
        result=self.common_action(action)
        if result is not None:return result
        if action['skill']!='pour':return dict(status='failed',reason='Unsupported skill')
        speed=float(action.get('speed_scale',1.))
        self.move(self.targets(pitcher_tilt=np.deg2rad(120)),3./speed,'tilt_pitcher')
        self.move(self.command,3.,'pour')
        self.move(self.targets(pitcher_tilt=0.),3./speed,'return_upright')
        self.move(self.command,2.,'settle')
        return dict(status='success',measurements=self.frames[-1]['measurements'])

    def reference(self):return ['pour']

    def wrong_action(self):self.move(self.targets(drive_Z=.04),4.,'lift_upright_without_pouring')
