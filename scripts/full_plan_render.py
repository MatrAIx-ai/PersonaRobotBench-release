"""Bounded saved-state render recovery; no new inference or physical actions."""
import argparse,json,time,subprocess,os,signal,ast
from pathlib import Path
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/full_plan_20261022'
def view_arguments(renderer, view):
 """Reject unsupported view flags before acquiring a GPU or consuming retries."""
 if view is None:return []
 tree=ast.parse(Path(renderer).read_text())
 options={arg.value for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument' for arg in node.args if isinstance(arg,ast.Constant) and isinstance(arg.value,str)}
 if '--view' not in options:raise ValueError(f'{renderer} does not declare --view; omit it or choose a view-capable renderer')
 return ['--view',view]
def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True);p.add_argument('--tag',default='recovery');p.add_argument('--suffix',default='review');p.add_argument('--renderer',type=Path);p.add_argument('--view');a=p.parse_args();runtime=resolve_runtime(ROOT);job=ROOT;results=[]
 renderer=a.renderer.resolve() if a.renderer else ROOT/'scripts/components_signing_go_render.py'
 extra=view_arguments(renderer,a.view)
 for value in a.runs:
  run=BASE/value
  for attempt in range(1,4):
   out=run.parent/(run.name+f'_{a.suffix}_attempt{attempt:02d}')
   if out.exists():raise RuntimeError('refuse existing render output')
   cmd=['flock',str(runtime.lock_path),*runtime.command([str(a.renderer.resolve() if a.renderer else ROOT/'scripts/components_signing_go_render.py'),'--run',str(run),'--out',str(out)])]
   cmd+=extra
   with (run.parent/(out.name+'.log')).open('x') as log:
    proc=subprocess.Popen(cmd,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);started=None;timed=False
    while proc.poll() is None:
     if out.exists() and started is None:started=time.monotonic()
     (BASE/'render_batch_heartbeat.json').write_text(json.dumps(dict(pid=proc.pid,current=value,attempt=attempt,state='STARTED' if started else 'WAIT_SHARED_LOCK',heartbeatUTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())))
     if started and (time.monotonic()-started>450 or (time.monotonic()-started>300 and not any(out.glob('frame_*.png')))):
      (out/'watchdog_failure.json').write_text(json.dumps(dict(reason='PRE_FRAME_TIMEOUT' if not any(out.glob('frame_*.png')) else 'RENDER_TIMEOUT',elapsed_since_lock_acquisition=time.monotonic()-started,owned_group=proc.pid,command=cmd,saved_trace_reused=True)))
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
