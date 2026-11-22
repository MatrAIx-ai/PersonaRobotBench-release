"""One bounded clip177 B smoke through the existing Astra/contact pipeline.

Use a fresh prepared --profile-handoff job. The broker lives for the whole
episode, including long physics actions. No scoring fallback or reference action
injection. Source-persona criteria remain independent and may be unavailable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from components_runtime import resolve_runtime
from v2d_profile_handoff import attach_public_handoff

ROOT = Path(__file__).resolve().parents[1]


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wall-seconds', type=int, default=600)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args(argv)
    if not 60 <= args.wall_seconds <= 1800:
        parser.error('--wall-seconds must be between60 and1800')
    job = args.job.resolve()
    manifest = json.loads((job/'prepared.json').read_text())
    if manifest.get('clip') != 177 or not manifest.get('profile_handoff'):
        parser.error('This validated smoke targets contact clip177 with a frozen profile handoff')
    if (job/'outputs/contact_transfer/clip_177/verification.json').exists() or any((job/'spool').glob('*/requests/*.json')):
        parser.error('Use a fresh job; previous execution evidence must be preserved')
    for name, digest in manifest['source_files'].items():
        if hashlib.sha256((job/name).read_bytes()).hexdigest() != digest:
            parser.error('Frozen job source changed: ' + name)
    binding = attach_public_handoff({'clip_id':177}, job)
    if args.validate_only:
        print(json.dumps({'status':'PREPARED_CONTEXT_VALIDATED_NOT_EXECUTED','profile_handoff':binding}))
        return 0
    runtime = resolve_runtime(ROOT)
    env = runtime.environment(job); env['OMP_NUM_THREADS'] = '4'
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    broker = [sys.executable,str(ROOT/'scripts/astra_broker.py'),'--host','local',
              '--remote-spool',str(job/'spool'),'--work',str(job/'inference'),
              '--reasoning-effort','medium','--workers','1','--task-filter','v2d_clip177_autonomous',
              '--max-requests','20','--timeout','150','--idle-exit',str(args.wall_seconds+50)]
    simulation = runtime.command([job/'scripts/experiment_contact_transfer.py','--number','177',
              '--tag','clip_177','--scene',manifest['scene'],'--closure','1','--planner-spool',job/'spool',
              '--persona','B','--stress','none'])
    record = {'status':'STARTING','model':'gpt-6-astra','reasoning_effort':'medium',
              'episode_count':1,'seed':None,'initial_state':'Released fixed initial scene',
              'persona':'B','persona_source':'Designed preference; not a dataset-derived persona',
              'source_persona_status':'NOT_EVALUATED','profile_handoff':binding,
              'runtime':runtime.record(),'broker_command':broker,'simulation_command':simulation,
              'wall_limit_s':args.wall_seconds,'queued_unix':time.time(),
              'launch_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'prepared_sha256':hashlib.sha256((job/'prepared.json').read_bytes()).hexdigest()}
    def save(): (out/'execution.json').write_text(json.dumps(record,indent=2)+'\n')
    save()
    with runtime.lock():
        record['started_unix']=time.time(); save()
        with (out/'broker.log').open('w') as bf, (out/'simulator.log').open('w') as sf:
            bp=subprocess.Popen(broker,cwd=ROOT,stdout=bf,stderr=subprocess.STDOUT,start_new_session=True)
            sp=None
            try:
                sp=subprocess.Popen(simulation,cwd=job,env=env,stdout=sf,stderr=subprocess.STDOUT,start_new_session=True)
                record['simulator_exitcode']=sp.wait(timeout=args.wall_seconds)
            except subprocess.TimeoutExpired:
                record['status']='WALL_TIMEOUT'
            except BaseException as exc:
                record['status']='LAUNCH_ABORTED'; record['error']=type(exc).__name__+': '+str(exc)
                raise
            finally:
                if sp is not None:
                    terminate(sp); record['simulator_exitcode']=sp.returncode
                terminate(bp); record['broker_exitcode']=bp.returncode
                record['finished_unix']=time.time(); save()
    verification=job/'outputs/contact_transfer/clip_177/verification.json'
    if record['status']=='STARTING':
        result=json.loads(verification.read_text()) if verification.is_file() else {}
        record['status']='EXECUTED_CHECK_SCORERS' if (record.get('simulator_exitcode')==0 and result and not result.get('error')) else 'EXECUTION_ERROR'
        record['driver_error']=result.get('error')
        record['verification_sha256']=hashlib.sha256(verification.read_bytes()).hexdigest() if verification.is_file() else None
        save()
    if record['status']=='EXECUTED_CHECK_SCORERS':
        record['scorers']=[]
        for name in ('score_contact_astra.py','score_autonomous_astra.py'):
            with (out/(name+'.log')).open('w') as log:
                scored=subprocess.run([str(runtime.python),str(job/'scripts'/name),'--recording',str(verification.parent)],
                                      cwd=job,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=90)
            record['scorers'].append({'script':name,'exitcode':scored.returncode})
            if scored.returncode:
                record['status']='SCORER_ERROR'; break
        else:
            record['status']='EXECUTED_AND_SCORED'
        save()
    print(json.dumps(record,indent=2))
    return 0 if record['status']=='EXECUTED_AND_SCORED' else 1


if __name__=='__main__': raise SystemExit(main())
