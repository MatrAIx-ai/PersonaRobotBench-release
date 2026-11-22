#!/usr/bin/env python3
"""Freeze one existing original source scene for a bounded passive readback.

Only identical Python/Kit dependency paths relocate. No object, support, robot
reset or source bytes change. This probe supplies a baseline, not qualification.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
FROZEN=Path('/home/haichao/code/PersonaRobotBench-arctic416-immutable-producer-20261113')
ROOT=Path(__file__).resolve().parents[1]
STAGING=Path('/home/haichao/code/persona_pilot_staging/validation_runs')
sys.path.insert(0,str(FROZEN/'scripts'))
import arctic_frozen_control_launcher as frozen
from arctic_control_relocation import exact_source
from prepare_arctic_frozen_controls import rebind_code
from components_runtime import resolve_runtime
import arctic_g1_grasp_run as worker
import audit_arctic_g1_initial_collisions as collisions


def save(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def prepare(number,parent,out):
    out.mkdir(parents=True,exist_ok=False);candidate=out/'candidate';candidate.mkdir()
    spec=json.loads((parent/'g1_candidate.json').read_text());changes=[]
    assert spec['number']==number
    spec=rebind_code(copy.deepcopy(spec),ROOT,FROZEN,changes)
    shutil.copyfile(parent/'initial.usda',candidate/'initial.usda');save(candidate/'g1_candidate.json',spec)
    worker.base.preflight(candidate);source=exact_source(spec,FROZEN)
    audit=collisions.audit(candidate);save(out/'initial_collision_audit.json',audit)
    assert audit['status']=='NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP'
    worker.prepare(candidate,out/'no_action_job',mode='no_action',selected='right_index_elastomer',opposing='right_thumb_elastomer',part='base')
    manifest=json.loads((STAGING/'arctic411_immutable_controls_20261113_run01/producer_manifest.json').read_text())
    relative=str(Path(source['target_checker']['path']).relative_to(FROZEN));manifest['files'][relative]=frozen.artifact(source['target_checker']['path'])
    m=out/'producer_manifest.json';save(m,manifest);frozen.read_manifest(m,frozen.artifact(m)['sha256'])
    runtime=resolve_runtime(FROZEN);assert runtime.record()==manifest['runtime'];env=runtime.environment(FROZEN);env['PRB_ARCTIC_REGISTRY_B05']='1'
    args=[str(FROZEN/'scripts/arctic_frozen_control_launcher.py'),'--manifest',str(m),'--manifest-sha256',frozen.artifact(m)['sha256'],
          '--worker',str(FROZEN/'scripts/arctic_g1_grasp_run.py'),'--job',str(out/'no_action_job'),'--out',str(out/'no_action_episode'),
          '--origin-receipt',str(out/'preflight_origins.json'),'--preflight-only']
    with (out/'preflight.log').open('x') as log:done=subprocess.run([str(runtime.python),'-B',*args],cwd=FROZEN,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    assert done.returncode==0
    args=args[:-1];args[args.index('--origin-receipt')+1]=str(out/'executed_origins.json');args+=['--wall-seconds','120']
    command=[str(runtime.python),'-B',str(FROZEN/'scripts/run_v2d_guarded.py'),'--out',str(out/'guard01'),'--timeout','180','--queue-timeout','3600',
             '--lock',str(runtime.lock_path),'--cwd',str(FROZEN),'--',*runtime.command(args)]
    save(out/'plan.json',{'source':number,'status':'FROZEN_PASSIVE_ONLY_NOT_QUALIFIED','command':command,'runtime':runtime.record(),'exact_source':source,
        'candidate':frozen.artifact(candidate/'g1_candidate.json'),'original_candidate':frozen.artifact(parent/'g1_candidate.json'),
        'unchanged_scene_sha256':spec['scene_sha256'],'code_relocations_identical_bytes':changes,'manifest':frozen.artifact(m),
        'source_arrays_reset_object_support_unchanged':True,'model_calls':0,'native_physical_qualification':False,'author':frozen.artifact(__file__)})
    print(json.dumps({'status':'CPU_PASSIVE_READY','source':number,'plan':str(out/'plan.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--number',type=int,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.number,a.candidate.resolve(),a.out.resolve())
