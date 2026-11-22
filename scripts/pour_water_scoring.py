"""Measured PBD water -> unchanged upstream water-transfer rules.

Trace NPZ: time[T], particle_ids[P], particle_positions[T,P,3],
pitcher_position[T,3], pitcher_quaternion_wxyz[T,4], cup_position[T,3],
cup_quaternion_wxyz[T,4], cup_linear_velocity[T,3]. Particle count/identity
must remain constant; invalid telemetry never becomes zero-volume success.
"""
import argparse
import copy
import importlib
import inspect
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]


def bound_water_config(binding):
    c=copy.deepcopy(binding['bound_config'])
    rules=c['target_rules'];flat={k:v for group in rules.values() for k,v in group.items()}
    c['target_rules']={'receiving_cup':{k:flat[k] for k in ['cup_volume','cup_speed']},
                       'pitcher':{'pitcher_volume':flat['pitcher_volume']},
                       'water_inventory':{'spill_volume':flat['spill_volume']}}
    return c


def vessel_masks(points,position,quat,geometry):
    local=Rotation.from_quat(np.asarray(quat)[[1,2,3,0]]).inv().apply(points-position)
    # Actual hollow vessel is a 24-sided wall assembly, not a solid cylinder.
    a=np.arange(geometry['wall_count'])*2*np.pi/geometry['wall_count']
    signed=local[:,0,None]*np.cos(a)[None,:]+local[:,1,None]*np.sin(a)[None,:]
    inside=(signed <= geometry['inner_apothem_m']+1e-9).all(axis=1)
    return inside & (local[:,2]>=geometry['inner_bottom_z_m']-1e-9) & (local[:,2]<geometry['rim_z_m'])


def quantities(points,poses,model):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Missing/nonfinite particle observations')
    if len(points)!=model['particle_count']:
        raise ValueError('Particle loss or duplication; volume balance is not observable')
    masks={}
    for name in ['pitcher','receiving_cup']:
        p,q=map(np.asarray,poses[name])
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1)>.01:
            raise ValueError('Invalid measured vessel pose')
        masks[name]=vessel_masks(points,p,q,model['vessels'][name])
    if np.any(masks['pitcher']&masks['receiving_cup']):
        raise ValueError('Ambiguous overlapping vessel interiors')
    volume=model['particle_volume_ml']
    if not np.isfinite(volume) or volume<=0:raise ValueError('Invalid particle volume calibration')
    result={name:float(mask.sum()*volume) for name,mask in masks.items()}
    result['spill_volume']=float((~(masks['pitcher']|masks['receiving_cup'])).sum()*volume)
    result['total_volume']=float(len(points)*volume)
    return result


def upstream_check(config,data,provenance):
    candidates=[ROOT/'success_check',ROOT/'work/clip-119-publish/success_check',ROOT/'work/persona-branch-review-20261008/success_check']
    checker=next((p for p in candidates if p.is_dir()),None)
    if checker is None:raise ValueError('Upstream success_check unavailable')
    if str(checker) not in sys.path:sys.path.insert(0,str(checker))
    from preprocessing.prepare import prepare_context
    from preprocessing.validation import CannotEvaluate,InvalidInput
    try:
        ctx=prepare_context(config,data,'strict' if provenance=='robot_execution' else 'preview')
        module=importlib.import_module('rules.test_water_transfer');state=module.prepare(ctx)
        checks={}
        for name,fn in inspect.getmembers(module,inspect.isfunction):
            if name.startswith('test_'):
                try:fn(state);checks[name]=True
                except AssertionError:checks[name]=False
        return dict(task_outcome='PASS' if checks and all(checks.values()) else 'FAIL',checks=checks,
                    failed_checks=[k for k,v in checks.items() if not v])
    except (CannotEvaluate,InvalidInput) as error:
        return dict(task_outcome='NOT_EVALUABLE',error=str(error))


def score(trace,config,model,provenance='robot_execution',initial_index=0):
    try:return _score(trace,config,model,provenance,initial_index)
    except (ValueError,KeyError,TypeError,IndexError) as error:
        return dict(task_outcome='NOT_EVALUABLE',error=str(error))


def _score(x,c,model,provenance,initial_index):
    # NpzFile decompresses on every __getitem__; materialize each signal once.
    keys=['time','particle_ids','particle_positions','pitcher_position','pitcher_quaternion_wxyz',
          'cup_position','cup_quaternion_wxyz','cup_linear_velocity']
    x={key:np.asarray(x[key]) for key in keys}
    t=np.asarray(x['time'],float);ids=np.asarray(x['particle_ids'])
    if t.ndim!=1 or len(t)<3 or not np.isfinite(t).all() or not np.all(np.diff(t)>0):
        raise ValueError('Invalid measured clock')
    if initial_index<0 or initial_index>=len(t)-1:raise ValueError('Invalid initial observation index')
    if len(ids)!=model['particle_count'] or len(np.unique(ids))!=len(ids):raise ValueError('Lost/duplicate particle identities')
    shapes=dict(particle_positions=(model['particle_count'],3),pitcher_position=(3,),pitcher_quaternion_wxyz=(4,),
                cup_position=(3,),cup_quaternion_wxyz=(4,),cup_linear_velocity=(3,))
    for key,tail in shapes.items():
        arr=np.asarray(x[key]);
        if arr.shape!=(len(t),)+tail or not np.isfinite(arr).all():raise ValueError('Invalid observation '+key)
    if np.max(np.diff(t))>c['time_window_rules']['max_gap_s']+1e-9:raise ValueError('Telemetry gap exceeds upstream threshold')
    frames=[];quant=[]
    for i,stamp in enumerate(t):
        poses={'pitcher':(x['pitcher_position'][i],x['pitcher_quaternion_wxyz'][i]),
               'receiving_cup':(x['cup_position'][i],x['cup_quaternion_wxyz'][i])}
        q=quantities(x['particle_positions'][i],poses,model);quant.append(q)
        values=dict(cup_volume=(q['receiving_cup'],'ml','receiving_cup'),
                    pitcher_volume=(q['pitcher'],'ml','pitcher'),spill_volume=(q['spill_volume'],'ml','water_inventory'),
                    cup_speed=(float(np.linalg.norm(x['cup_linear_velocity'][i])),'m/s','receiving_cup'))
        frames.append(dict(t=float(stamp),measurements={k:dict(value=v,unit=u,entity_id=e,valid=True,
                         source='fixture' if provenance=='synthetic_fixture' else 'simulator_state') for k,(v,u,e) in values.items()}))
    hold=c['time_window_rules']['hold_s']
    initial_q=quant[initial_index];epsilon=model['particle_volume_ml']+1e-8
    if (abs(initial_q['pitcher']-model['initial_amount_ml'])>epsilon or initial_q['receiving_cup']>epsilon
        or initial_q['spill_volume']>epsilon):
        raise ValueError('Initial shared task state is not ready: full pitcher, empty cup, negligible initial spill required')
    start=max(initial_index+1,int(np.searchsorted(t,t[-1]-hold,side='right')-1))
    data=dict(schema_version='1.0',sample=c['sample'],
              provenance=dict(kind=provenance,run_id='pour-water-object-telemetry',producer='isaac_pbd_volume_adapter',clock='measured'),
              initial=frames[initial_index],final_window=frames[start:])
    result=upstream_check(c,data,provenance)
    result.update(initial_quantities_ml=quant[initial_index],final_quantities_ml=quant[-1],
                  final_cup_speed_m_s=float(np.linalg.norm(x['cup_linear_velocity'][-1])),
                  final_window_duration_s=float(t[-1]-t[start]),
                  particle_volume_ml=model['particle_volume_ml'],thresholds_unchanged=True,
                  source_owner='pitcher',target_owner='receiving_cup',
                  initial_state_ready=True,
                  calibration_scope='Declared equal-volume PBD particles; not experimentally calibrated continuum water')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[120,159],required=True)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--initial-index',type=int,default=0)
    p.add_argument('--config',type=Path);p.add_argument('--model',type=Path,help='Measured water model JSON, or a source fixture.json containing water_measurement');p.add_argument('--diagnostic',action='store_true');a=p.parse_args()
    binding=json.loads((ROOT/f'motion_player/task_models/clips/{a.number}/criteria_binding.json').read_text())
    config=json.loads(a.config.read_text()) if a.config else bound_water_config(binding)
    model=json.loads((a.model or ROOT/'motion_player/task_models/groups/pour_water/water_measurement.json').read_text());model=model.get('water_measurement',model)
    with np.load(a.trace,allow_pickle=False) as x:result=score(x,config,model,'synthetic_fixture' if a.diagnostic else 'robot_execution',a.initial_index)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
