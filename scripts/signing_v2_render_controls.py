"""Render frozen saved calibration states under the common GPU lock."""
import json,subprocess,time
from pathlib import Path
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/signing_semantics_v2_20261019';C=BASE/'physical_calibration01'
def main():
 runtime=resolve_runtime(ROOT);job=C/'job'
 for key in ['flex','direction','index_shape','no_action']:
  out=C/(key+'_close');cmd=['flock',str(runtime.lock_path),*runtime.command([str(job/'scripts/components_signing_semantic_render.py'),'--run',str(C/key),'--out',str(out)])]
  with (C/(key+'_render.log')).open('x') as log:
   p=subprocess.Popen(cmd,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   while p.poll() is None:
    state=json.loads((BASE/'progress.json').read_text());state.update(batch_status='CALIBRATION_RENDER',current_control=key,renderPID=p.pid,heartbeatUTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat());tmp=BASE/'progress.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(BASE/'progress.json');time.sleep(10)
   if p.returncode:raise RuntimeError(f'render {key} failed')
 (C/'renders_finished.json').write_text(json.dumps({'status':'FINISHED'}))
if __name__=='__main__':main()
