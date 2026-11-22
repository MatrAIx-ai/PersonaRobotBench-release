"""Analytic particle/owner/time-window regressions, not robot success demos."""
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pour_water_scoring import quantities,score,bound_water_config
ROOT=Path(__file__).resolve().parents[1]


def fixture(number=120,cup_particles=600,spill_particles=0):
    folder=ROOT/'motion_player/task_models/groups/pour_water'
    model=json.loads((folder/'water_measurement.json').read_text())
    c=bound_water_config(json.loads((ROOT/f'motion_player/task_models/clips/{number}/criteria_binding.json').read_text()))
    t=np.arange(0,2.01,.05);n=model['particle_count']
    p=np.array([.74,.23,.802]);cup=np.array([.63,-.19,.802])
    rng=np.random.default_rng(42);offset=rng.uniform([-.02,-.02,.015],[.02,.02,.06],(n,3))
    pts=np.tile(p+offset,(len(t),1,1))
    pts[t>=.5,:cup_particles]=cup+offset[:cup_particles]
    if spill_particles:pts[t>=.5,cup_particles:cup_particles+spill_particles]=offset[cup_particles:cup_particles+spill_particles]+[1.4,0,0]
    x=dict(time=t,particle_ids=np.arange(n),particle_positions=pts,
           pitcher_position=np.tile(p,(len(t),1)),pitcher_quaternion_wxyz=np.tile([1.,0,0,0],(len(t),1)),
           cup_position=np.tile(cup,(len(t),1)),cup_quaternion_wxyz=np.tile([1.,0,0,0],(len(t),1)),
           cup_linear_velocity=np.zeros((len(t),3)))
    return x,c,model


def main():
    results=[]
    def check(name,x,c,m,expected):
        got=score(x,c,m,'synthetic_fixture')
        assert got['task_outcome']==expected,(name,got)
        results.append(dict(case=name,expected=expected,observed=got['task_outcome']))
    for number in [120,159]:
        x,c,m=fixture(number);check(f'{number}_positive_synthetic',x,c,m,'PASS')
        # Owners differ; no numerical criterion has been relaxed.
        assert c['target_rules']['pitcher']=={'pitcher_volume':{}}
        index=json.loads((ROOT/'motion_player/index.json').read_text())
        original=json.loads((ROOT/'motion_player/success_criteria.json').read_text())['samples'][index['samples'][number-1]['key']]['config']
        flatten=lambda cfg:{k:v for owner in cfg['target_rules'].values() for k,v in owner.items()}
        assert flatten(c)==flatten(original) and c['task_rules']==original['task_rules'] and c['time_window_rules']==original['time_window_rules']
    for name,cup,spill,expected in [('no_action',0,0,'FAIL'),('too_little',200,0,'FAIL'),
                                    ('spill_over_limit',600,40,'FAIL'),('all_water_in_cup',1036,0,'PASS'),
                                    ('spill_below_limit',600,25,'PASS')]:
        x,c,m=fixture(cup_particles=cup,spill_particles=spill);check(name,x,c,m,expected)
    x,c,m=fixture();x['cup_linear_velocity'][-5:,0]=.04;check('cup_moving',x,c,m,'FAIL')
    x,c,m=fixture();x['particle_ids'][1]=x['particle_ids'][0];check('duplicate_particle_identity',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['particle_positions']=x['particle_positions'][:,:-1];check('lost_particle',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['particle_positions'][0,0,0]=np.nan;check('nan_particle',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['cup_position'][:]=x['pitcher_position'];check('overlapping_vessels',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['cup_quaternion_wxyz'][:]=[0,0,0,0];check('invalid_orientation',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x={k:v[-5:] if k!='particle_ids' else v for k,v in x.items()};check('short_completion_window',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['time'][1:]+=.2;check('clock_gap',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['particle_positions'][0,:20]=x['cup_position'][0]+[0,0,.03]
    check('prefilled_cup_invalid_initial_state',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();x['particle_positions'][0,:20]=[1.5,0,.8]
    check('initial_spill_cannot_be_subtracted_away',x,c,m,'NOT_EVALUABLE')
    x,c,m=fixture();angle=Rotation.from_euler('z',.7)
    for key in ['particle_positions','pitcher_position','cup_position']:
        arr=x[key];x[key]=angle.apply(arr.reshape(-1,3)).reshape(arr.shape)+[2,3,1]
    for key in ['pitcher_quaternion_wxyz','cup_quaternion_wxyz']:
        x[key][:]=angle.as_quat()[[3,0,1,2]]
    check('rigid_scene_transform_invariance',x,c,m,'PASS')
    return dict(status='PASS',scope='Synthetic upstream-scorer regression and analytic geometry; not physical robot demonstrations',cases=results)


if __name__=='__main__':print(json.dumps(main(),indent=2))
