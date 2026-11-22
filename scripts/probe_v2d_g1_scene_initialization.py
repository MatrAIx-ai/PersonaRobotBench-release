"""Explicit scene initialization probe, not a policy or task acceptance.

Reuse the actual free-base G1 physics/sensors without a participant handoff or
policy factory. Source asset IDs are checked against the static source audit;
no original motion is loaded as robot commands. All poses remain readbacks.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import types

sys.path.insert(0,str(Path(__file__).resolve().parent))
from v2d_laptop_episode import reset,advance,initial_placement_gate,observe,replay,sha
from v2d_laptop_checker import CONTRACT
from persona_bridge.astra import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','output','shared-lock','asset-audit'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--id',type=int,required=True);p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--execute-engineering',action='store_true');a=p.parse_args()
    if os.name!='posix' or not a.execute_engineering:p.error('Explicit CS01 engineering execution required')
    scene=a.scene.resolve(strict=True);build=json.loads((scene.parent/'build.json').read_text())
    source=json.loads(a.asset_audit.read_text());row=next(r for r in source['rows'] if r['id']==a.id)
    if sha(scene)!=build['output_scene_sha256'] or not build['source_geometry_points_preserved']:raise ValueError('Scene build binding mismatch')
    inputs=build['input_sha256'];scenes={v for k,v in inputs.items() if Path(k).name=='scene.usdc'};urdfs={v for k,v in inputs.items() if Path(k).suffix=='.urdf'}
    if row['source_scene_sha256'] not in scenes or row['urdf_sha256'] not in urdfs or row['family']!=build.get('object_class'):
        raise ValueError('Scene/reference ID source asset mismatch')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report={'status':'QUEUED','owner_pid':os.getpid(),'id':a.id,'mode':'engineering_scene_initialization',
        'owner':'Zongtan Li','batch':'B07','scope':__doc__,'source_scene_sha256':sha(scene),
        'asset_audit_sha256':sha(a.asset_audit),'driver_sha256':sha(__file__),'model_calls':0,
        'task_status':'NOT_EVALUATED','persona_status':'UNVERIFIED','physical_quality':'NOT_EVALUATED',
        'source_replay':False,'original_motion_modified':False,'complete_workflow_acceptance':False}
    save=lambda:atomic_json(out/'episode.json',report)
    save();(out/'driver_snapshot.py').write_bytes(Path(__file__).read_bytes())
    # Physical initialization tolerances only; no laptop functional task is used.
    keys=('root_tilt_rad','joint_tolerance_rad','contact_N','loaded_penetration_m','support_height_slack_m','linear_speed_m_s','angular_speed_rad_s')
    c={'scene':scene,'out':out,'trace':[],'time_s':0.,'contract':{k:CONTRACT[k] for k in keys},'terminated':False}
    atomic_json(out/'frozen_initialization_contract.json',c['contract'])
    import inspect
    for fn in (reset,initial_placement_gate):
        path=Path(inspect.getfile(fn));target=out/('dependency_'+path.stem+'.py')
        if not target.exists():target.write_bytes(path.read_bytes())
    import fcntl
    with a.shared_lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import subprocess
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<20000:raise RuntimeError('GPU busy; no concurrent initialization start')
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,renderer='RaytracedLighting',multi_gpu=False,active_gpu=a.gpu,
            physics_gpu=a.gpu,create_new_stage=False,limit_cpu_threads=6));c['app']=app
        try:
            reset(c)
            report.update(status='MEASURING_INITIALIZATION',provenance=c['provenance'],joint_names=c['names'],
                joint_limits_rad=c['limits'].tolist(),start_index=c['start_index'],asset_scene_sha256=sha(out/'asset_scene.usdc'));save()
            try:initial_placement_gate(c);report['reset_gate_passed']=True
            except RuntimeError:report['reset_gate_passed']=False
            (out/'reset_gate.json').write_bytes((out/'initial_placement_gate.json').read_bytes())
            # Sensor-only engineering capture: no source user/persona is fabricated.
            c['handoff']=types.SimpleNamespace(observation=lambda raw,**_:raw)
            from PIL import Image
            observation=observe(c);Image.fromarray(observation['cameras']['head']).save(out/'initial_live.png')
            atomic_json(out/'initial_robot_proprioception.json',observation['robot'])
            advance(c,1.5,c['target'])
            try:initial_placement_gate(c);report['held_gate_passed']=True
            except RuntimeError:report['held_gate_passed']=False
            observation=observe(c);Image.fromarray(observation['cameras']['head']).save(out/'terminal_live.png')
            report['status']='INITIALIZATION_PROBE_PASS' if report['reset_gate_passed'] and report['held_gate_passed'] else 'INITIALIZATION_PROBE_FAIL'
        except BaseException:
            import traceback
            report.update(status='ENGINEERING_ERROR',error=traceback.format_exc())
        finally:
            if c['trace']:replay(c);report['trace_sha256']=sha(out/'measured_state.npz')
            report['original_scene_unchanged']=sha(scene)==report['source_scene_sha256'];save();app.close()
    return 0 if report['status']=='INITIALIZATION_PROBE_PASS' else 1


if __name__=='__main__':raise SystemExit(main())
