"""Bounded saved-state render recovery; no new inference or physical actions."""
import argparse,json,time,subprocess,os,signal
from pathlib import Path
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/signing_semantics_v3_20261020'
def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True);p.add_argument('--tag',default='recovery');p.add_argument('--suffix',default='review');p.add_argument('--renderer',type=Path);p.add_argument('--view',default='upper');a=p.parse_args();runtime=resolve_runtime(ROOT);job=BASE/'thumb_calibration01/job';results=[]
 for value in a.runs:
  run=BASE/value
  for attempt in range(1,4):
   out=run.parent/(run.name+f'_{a.suffix}_attempt{attempt:02d}')
   if out.exists():raise RuntimeError('refuse existing render output')
   cmd=['flock',str(runtime.lock_path),*runtime.command([str(a.renderer.resolve() if a.renderer else job/'scripts/components_signing_semantic_render.py'),'--run',str(run),'--out',str(out)])]
   if a.renderer:cmd+=['--view',a.view]
   with (run.parent/(out.name+'.log')).open('x') as log:
    proc=subprocess.Popen(cmd,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);started=None;timed=False
    while proc.poll() is None:
     if out.exists() and started is None:started=time.monotonic()
     (BASE/'render_batch_heartbeat.json').write_text(json.dumps(dict(pid=proc.pid,current=value,attempt=attempt,state='STARTED' if started else 'WAIT_SHARED_LOCK',heartbeatUTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())))
     if started and time.monotonic()-started>360:
      os.killpg(proc.pid,signal.SIGTERM);time.sleep(3)
      if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL)
      proc.wait();timed=True;break
     time.sleep(10)
   result=dict(run=str(run),out=str(out),exit=proc.returncode,timed_out=timed);results.append(result)
   (BASE/('render_batch_'+a.tag+'_results.json')).write_text(json.dumps(results,indent=2))
   if proc.returncode==0:break
  else:raise RuntimeError('three render attempts failed')
 (BASE/('render_batch_'+a.tag+'_finished.json')).write_text(json.dumps({'status':'FINISHED'}))
if __name__=='__main__':main()
