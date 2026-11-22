"""Freeze one native primary410 passive readback; no model or qualification."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys

PRODUCER=Path('/home/haichao/code/PersonaRobotBench-arctic410-primary-immutable-producer-20261114')
COMMIT='55de25c5edc05cde9b60f78aaa1f2e42e42eb3d4'
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=Path('/home/haichao/code/PersonaRobotBench')


def save(p,v):
    with p.open('x') as stream:json.dump(v,stream,indent=2,allow_nan=False);stream.write('\n')


def prepare(candidate,out):
    os.environ.update(PRB_ARCTIC_REGISTRY_PRIMARY410='1',PRB_ARCTIC_REGISTRY_B05='1',PRB_RUNTIME_ROOT=str(RUNTIME))
    sys.path.insert(0,str(PRODUCER/'scripts'))
    import arctic_frozen_control_launcher as frozen
    from arctic_control_relocation import exact_source
    import arctic_g1_grasp_run as worker
    from components_runtime import resolve_runtime
    from audit_arctic_g1_initial_collisions import audit
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRODUCER,text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=PRODUCER).strip()
    spec=worker.base.preflight(candidate);assert spec['number']==410
    own=exact_source(spec,PRODUCER);collision=audit(candidate)
    assert collision['status']=='NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP'
    out.mkdir(parents=True,exist_ok=False);save(out/'initial_collision_audit.json',collision)
    worker.prepare(candidate,out/'no_action_job',mode='no_action',selected='right_index_elastomer',opposing='right_thumb_elastomer',part='base')
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=PRODUCER).decode().split('\0')
    required={'motion_player/index.json','manifests/arctic.json','reports/internal_data_delivery/arctic_artifacts.json',
        'reports/internal_data_delivery/arctic_files.json',str(Path(own['target_checker']['path']).relative_to(PRODUCER))}
    names=sorted({n for n in tracked if n.endswith(('.py','.kit'))}|required)
    runtime=resolve_runtime(PRODUCER);runtime_files=[frozen.artifact(runtime.python),frozen.artifact(runtime.python.parent.parent/'pyvenv.cfg')]
    if runtime.wrapper:runtime_files.append(frozen.artifact(runtime.wrapper))
    manifest=dict(schema_version='arctic.frozen_control_producer/1',producer_root=str(PRODUCER),original_mutable_root=str(ROOT),
        files={n:frozen.artifact(PRODUCER/n) for n in names},runtime=runtime.record(),runtime_files=runtime_files,producer_commit=COMMIT)
    m=out/'producer_manifest.json';save(m,manifest);frozen.read_manifest(m,frozen.artifact(m)['sha256'])
    env=runtime.environment(PRODUCER);env.update(PRB_ARCTIC_REGISTRY_PRIMARY410='1',PRB_ARCTIC_REGISTRY_B05='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    args=[str(PRODUCER/'scripts/arctic_frozen_control_launcher.py'),'--manifest',str(m),'--manifest-sha256',frozen.artifact(m)['sha256'],
        '--worker',str(PRODUCER/'scripts/arctic_g1_grasp_run.py'),'--job',str(out/'no_action_job'),'--out',str(out/'no_action_episode'),
        '--origin-receipt',str(out/'preflight_origins.json'),'--preflight-only']
    with (out/'preflight.log').open('x') as log:
        done=subprocess.run([str(runtime.python),'-B',*args],cwd=PRODUCER,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    assert done.returncode==0,'Retained frozen preflight failure'
    args=args[:-1];args[args.index('--origin-receipt')+1]=str(out/'executed_origins.json');args+=['--wall-seconds','120']
    command=[str(runtime.python),'-B',str(PRODUCER/'scripts/run_v2d_guarded.py'),'--out',str(out/'guard01'),
        '--timeout','180','--queue-timeout','3600','--lock',str(runtime.lock_path),'--cwd',str(PRODUCER),'--',*runtime.command(args)]
    save(out/'plan.json',dict(status='FROZEN_PASSIVE_READY_NOT_QUALIFIED',source=410,command=command,cwd=str(PRODUCER),
        environment_policy='Use resolve_runtime(PRODUCER).environment(PRODUCER), then exact overrides below; not a bare Python environment',
        environment_overrides={'PRB_ARCTIC_REGISTRY_PRIMARY410':'1','PRB_ARCTIC_REGISTRY_B05':'1','PRB_RUNTIME_ROOT':str(RUNTIME)},
        runtime=runtime.record(),exact_source=own,candidate=frozen.artifact(candidate/'g1_candidate.json'),manifest=frozen.artifact(m),
        author=frozen.artifact(__file__),model_calls=0,native_physical_qualification=False,source_arrays_unchanged=True,original_checker_unchanged=True))
    print(json.dumps({'status':'PASSIVE_PREFLIGHT_PASS','plan':str(out/'plan.json')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();prepare(a.candidate.resolve(),a.out.resolve())
