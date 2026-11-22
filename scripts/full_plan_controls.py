"""Bounded scripted metrology; no policy rollout and no query trajectories."""
import argparse,json,hashlib,shutil,subprocess,time,os,signal
from pathlib import Path
from datetime import datetime,timezone
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022'
def write(p,d):
 p=Path(p);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--driver',type=Path);p.add_argument('--clip',type=int,default=303);p.add_argument('--class-key',default='autsl:hungry');a=p.parse_args();out=BASE/a.name;out.mkdir(exist_ok=False);job=out/'job';(job/'scripts').mkdir(parents=True)
 old=ROOT/'outputs/claims/signing_semantics_v2_20261019/physical_calibration01/job/scripts'
 for f in old.glob('*.py'):shutil.copy2(f,job/'scripts'/f.name)
 if a.driver:
  for f in (ROOT/'scripts').glob('*.py'):shutil.copy2(f,job/'scripts'/f.name)
  shutil.copy2(a.driver,job/'scripts/components_signing_calibration_v2.py')
 runtime=resolve_runtime(ROOT);spec=json.loads(a.spec.read_text());write(out/'protocol.json',dict(spec=spec,scripted=True,policy=False,runtime=runtime.record(),seed='UNSEEDED',source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (job/'scripts').glob('*.py')},commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
 for name,sequence in spec.items():
  seq=out/(name+'.json');write(seq,sequence)
  for attempt in range(1,4):
   run=out/f'{name}_attempt{attempt:02d}';cmd=['flock',str(runtime.lock_path),*runtime.command([str(job/'scripts/components_signing_calibration_v2.py'),'--clip',str(a.clip),'--mode',name if name in ['control','no_action'] else 'control','--assets',str(ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'),'--out',str(run)])]
   if sequence is not None:cmd+=['--sequence',str(seq)]
   with (out/(run.name+'.log')).open('x') as log:
    proc=subprocess.Popen(cmd,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);started=None
    write(out/'owned_process.json',dict(pid=proc.pid,command=cmd,run=str(run)))
    while proc.poll() is None:
     if run.exists() and started is None:started=time.monotonic()
     heartbeat=dict(pid=proc.pid,runner_pid=os.getpid(),current_control=name,currentID=a.clip,currentclass=a.class_key,heartbeatUTC=datetime.now(timezone.utc).isoformat(),lock_state='ACQUIRED' if started else 'WAITING')
     write(out/'heartbeat.json',heartbeat)
     from full_plan_state import update
     if started:update(phase='physical controls',currentclass=a.class_key,currentID=a.clip,current_control=name,ownedPIDs=[proc.pid],lock_state='ACQUIRED')
     else:update()  # Waiting GPU work must not replace the active job's identity.

     elapsed=time.monotonic()-started if started else 0
     if (elapsed>300 and not (run/'initial.usda').exists()) or elapsed>450:
      write(run/'startup_failure.json',dict(pid=proc.pid,elapsed=elapsed,no_inference=True,reason='PRE_FRAME_TIMEOUT' if not (run/'initial.usda').exists() else 'CONTROL_TIMEOUT'))
      os.killpg(proc.pid,signal.SIGTERM);time.sleep(3)
      if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL)
      proc.wait();break
     time.sleep(5)
   if proc.returncode==0:break
   if (run/'trace.json').exists():raise RuntimeError('executed or partial control failed; diagnose before rerun')
  else:raise RuntimeError('three startup failures')
 write(out/'finished.json',dict(status='EXECUTED'))
if __name__=='__main__':main()
