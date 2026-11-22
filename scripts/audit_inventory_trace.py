"""Recompute inventory measurements from saved poses/forces, without simulation."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np


def reconstruct_frame(spec, frame, environment_class):
    class Body:
        def __init__(self, state): self.state=state
        def get_world_poses(self): return np.array([self.state['position']]),np.array([self.state['quaternion_wxyz']])
        def get_velocities(self): return np.array([self.state['velocity']])
        def get_contact_force_matrix(self,dt): return np.array([self.state['forces']])
    if set(frame['objects'])!=set(spec['objects']):raise ValueError('Object identities changed')
    if set(frame.get('residue',{}))!=set(spec.get('residue',{}).get('objects',{})):raise ValueError('Residue identities changed')
    for obj in [*frame['objects'].values(),*frame.get('residue',{}).values()]:
        q=np.asarray(obj['quaternion_wxyz']);v=np.r_[obj['position'],q,obj['velocity']]
        if not np.isfinite(v).all() or abs(np.linalg.norm(q)-1)>1e-4:raise ValueError('Invalid saved pose/velocity')
    for obj in frame['objects'].values():
        forces=np.asarray(obj['forces'])
        if forces.shape!=(len(spec['objects'])+3,3) or not np.isfinite(forces).all():
            raise ValueError('Invalid saved contact-force observations')
    if not np.isfinite(frame['t']) or any(not np.isfinite(np.asarray(frame[key])).all() for key in ['link_positions','link_quaternions','joints']):
        raise ValueError('Invalid time or robot readback')
    env=object.__new__(environment_class)
    env.a=SimpleNamespace(clip=spec['clip']);env.spec=spec;env.frames=[];env.trace=[];env.t=frame['t'];env.dt=spec.get('physics_dt',1/240)
    env.filters=['table',*spec['objects'],'left','right']
    env.bodies={name:Body(state) for name,state in frame['objects'].items()}
    env.residue_bodies={name:Body(state) for name,state in frame.get('residue',{}).items()}
    env.links=SimpleNamespace(get_world_poses=lambda:(np.asarray(frame['link_positions']),np.asarray(frame['link_quaternions'])))
    env.robot=SimpleNamespace(get_joint_positions=lambda:np.array([frame['joints']]))
    return env.sample(frame['label'])


def audit(job):
    job=Path(job).resolve();sys.path.insert(0,str(job/'scripts'))
    modules={name:importlib.import_module(name) for name in ['components_inventory','components_inventory_registry','interaction_scoring']}
    if any(Path(m.__file__).resolve().parent!=job/'scripts' for m in modules.values()):
        raise ValueError('Run in a fresh interpreter using the frozen job modules')
    read=lambda p:json.loads(p.read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    prep=read(job/'prepared.json');ev=job/'evidence';report=read(ev/'result.json');spec=read(ev/'scene.json')
    assert all(sha(job/name)==digest for name,digest in prep['source_files'].items())
    execution=read(job.parent/'execution.json');assert execution['driver_exit']==execution['broker_exit']==0 and execution['frozen_source_hashes_intact']
    assert report['parameters']['clip']==spec['clip']==prep['clip_id']
    trace=read(ev/'trace.json');measured=read(ev/'measurements.json')
    assert len(trace)==len(measured)>1 and np.all(np.diff([f['t'] for f in trace])>0)
    minimum=2.;finger_minimum=2.;peak_speed=0.;lost=set();rebuilt=[]
    for frame,expected in zip(trace,measured):
        actual=reconstruct_frame(spec,frame,modules['components_inventory'].InventoryEnvironment)
        assert actual==expected,('Reconstructed measurement mismatch',frame['t'])
        rebuilt.append(actual)
        for path,position in zip(spec['recorded_link_paths'],frame['link_positions']):
            if path.endswith('/left') or path.endswith('/right'):finger_minimum=min(finger_minimum,position[2]-.011)
        for name,obj in frame['objects'].items():
            w,x,y,z=obj['quaternion_wxyz'];half=np.array(spec['objects'][name]['size'])/2
            row=np.array([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
            minimum=min(minimum,obj['position'][2]-float(np.abs(row)@half))
            peak_speed=max(peak_speed,float(np.linalg.norm(obj['velocity'][:3])))
            pos=obj['position']
            if pos[2]<.5 or abs(pos[0])>.85 or abs(pos[1])>.7:lost.add(name)
    data=read(ev/'checker_input.json');config=read(ev/'bound_config.json');by_time={f['t']:f for f in rebuilt}
    assert data['initial']==by_time[data['initial']['t']]
    assert all(frame==by_time[frame['t']] for frame in data['final_window'])
    score=modules['interaction_scoring'].score(spec,config,data['initial'],data['final_window'])[0]
    assert score['outcome']==report['task']['outcome'] and score['checks']==report['task']['checks']
    original=read(job/spec['original_config_path']);assert sha(job/spec['original_config_path'])==spec['original_config_sha256']
    assert original['sample']==config['sample'] and original['time_window_rules']==config['time_window_rules']
    for k,v in original['task_rules'].items():
        if k not in ['object_goals','class_counts','stack_links']:assert config['task_rules'][k]==v
    if original['task_rules']['class_counts'] is not None:assert original['task_rules']['class_counts']==config['task_rules']['class_counts']
    pauses={};acquired={};order=[];active=None;transported=set();events=read(ev/'autonomous_events.json')
    for event in events:
        action=event['action'];name=action['object'];skill=action['skill']
        if skill=='pick' and event['result']['status']=='success':
            active=name;acquired[name]=True;order.append(name)
        if skill=='hold' and active and active not in transported:
            frames=[f for f in trace if event['start_s']+1e-10<f['t']<=event['end_s']+1e-10]
            assert frames,'No hold measurements'
            good=all(np.linalg.norm(f['objects'][active]['velocity'][:3])<.02 and min(np.linalg.norm(f['objects'][active]['forces'][-2:],axis=-1))>.05 for f in frames)
            if good:
                assert abs(event['end_s']-event['start_s']-action['duration_s'])<=spec.get('physics_dt',1/240)+1e-8
                pauses[active]=pauses.get(active,0.)+action['duration_s']
        if skill=='place':transported.add(name);active=None
    persona=modules['components_inventory_registry'].designed_persona_result(prep['persona'],spec['objects'],acquired,pauses,order,spec['clip']==137)
    assert persona==report['persona'],('Persona reconstruction differs',persona,report['persona'])
    diagnostics=dict(minimum_object_bottom_m=minimum,maximum_table_penetration_m=max(0.,.7-minimum),minimum_finger_table_clearance_m=finger_minimum-.7,maximum_object_speed_m_s=peak_speed,lost_object_ids=sorted(lost))
    if spec['clip']==137:
        residue=importlib.import_module('components_board_residue').measure_residue(spec['residue'],trace[-1]['residue'])
        assert residue==report['residue_diagnostics'];diagnostics['residue']=residue
    return dict(status='PASS_FROZEN_INVENTORY_TRACE_RESCORE',clip_id=spec['clip'],task=score,persona=persona,
                frame_count=len(trace),object_count=len(spec['objects']),source_persona='N/A',model_calls=0,
                original_thresholds_unchanged=True,physics_diagnostics=diagnostics,
                hashes={n:sha(ev/n) for n in ['result.json','scene.json','trace.json','measurements.json','checker_input.json']},
                scope='Every saved pose/force measurement reconstructed with frozen code. Physical diagnostics are separate from task outcome; no continuous-collision, source-fidelity or source-persona claim.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.job)
    with a.out.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ['status','clip_id','frame_count','object_count','physics_diagnostics']}))
