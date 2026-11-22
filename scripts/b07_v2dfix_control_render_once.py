"""Single released replay startup with CPU dependency and semantic artifact gates."""
import argparse,ast,hashlib,importlib.machinery,json,os,pathlib,signal,subprocess,sys,time
sys.dont_write_bytecode=True
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def validate(d):
 for f,h in d['source_hashes'].items():
  if sha(f)!=h:raise ValueError('Replay source changed:'+f)
 search=d['PYTHONPATH'].split(':');spec=importlib.machinery.PathFinder.find_spec('build_v2d_sports_g1_scene',search)
 if not spec or spec.origin!=d['framing_helper_path'] or sha(spec.origin)!=d['framing_helper_sha256']:raise ValueError('Framing import closure differs')
 for key,path in [('actual_actor_episode_sha256',d['input']+'/episode.json'),('actual_trace_sha256',d['input']+'/measured_state.npz')]:
  if sha(path)!=d[key]:raise ValueError('Replay actual input changed')
 if d['command'][d['command'].index('--output')+1]!=d['output'] or pathlib.Path(d['output']).exists():raise ValueError('Wrong/reused replay output')
 if d['command'][d['command'].index('--shared-lock')+1]!='/home/myid/zl00705/RoboBench_interaction_20261010/outputs/scale100/isaac_queue.lock' or d['command'][d['command'].index('--gpu')+1]!='6':raise ValueError('Replay common lock/GPU differs')
 return {'status':'CPU_CLOSURE_PASS','framing_resolved':spec.origin,'source_files_checked':len(d['source_hashes'])}
def main():
 a=argparse.ArgumentParser();a.add_argument('--plan',type=pathlib.Path,required=True);a.add_argument('--expected-plan-sha256',required=True);a.add_argument('--preflight',action='store_true');v=a.parse_args()
 if sha(v.plan)!=v.expected_plan_sha256:raise ValueError('Released replay plan changed')
 d=json.loads(v.plan.read_text());preflight=validate(d)
 if v.preflight:print(json.dumps(preflight));return 0
 env=dict(os.environ,**d['environment']);log=v.plan.parent/'replay05_actor.log';started=time.time()
 with log.open('x') as f:
  child=subprocess.Popen(d['command'],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);print('REPLAY_PID',child.pid,flush=True)
  try:childrc=child.wait(timeout=d['wall_seconds_max'])
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
   childrc=124
 error=None;checks={};render=None
 try:
  out=pathlib.Path(d['output']);render=json.loads((out/'render.json').read_text());video=out/'measured_replay.mp4'
  if childrc!=0 or render['status']!='RENDERED_MEASURED_STATE_CAMERA_OVERRIDE':raise ValueError('Replay process/semantic status failed')
  if render['source_trace_sha256']!=d['actual_trace_sha256'] or render['renderer_sha256']!=d['source_hashes'][d['command'][1]] or render['framing_helper_sha256']!=d['framing_helper_sha256']:raise ValueError('Replay source/trace binding failed')
  if sha(video)!=render['video_sha256'] or render['video_frames']!=len(render['replay_sample_indices']) or render['video_resolution']!=[1920,720] or render['view_layout']!='overview_plus_policy_head':raise ValueError('Replay video binding/layout failed')
  import numpy as np,imageio_ffmpeg
  with np.load(pathlib.Path(d['input'])/'measured_state.npz',allow_pickle=False) as z:t=z['time_s']
  tree=ast.parse(pathlib.Path(d['command'][1]).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='video_sample_indices');ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),d['command'][1],'exec'),ns);expected=ns['video_sample_indices'](t,15)
  if render['replay_sample_indices']!=expected or abs(render['measured_elapsed_s']-float(t[-1]-t[0]))>1e-8:raise ValueError('Replay measured clock sampling failed')
  reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24');meta=next(reader);count=sum(1 for _ in reader)
  if count!=render['video_frames'] or meta['size']!=(1920,720):raise ValueError('Full video decode/frame count failed')
  checks={'full_decode_frames':count,'decoded_resolution':meta['size'],'trace_sampling_exact':True,'video_sha256':sha(video),'render_report_sha256':sha(out/'render.json'),'manual_visual_review':'PENDING'}
 except Exception as exc:error=type(exc).__name__+': '+str(exc)
 rc=0 if error is None else 2
 receipt={'schema':'b07_v2dfix_replay_single_run.v1','status':'TECHNICAL_REPLAY_VERIFIED' if rc==0 else 'REPLAY_REJECTED','returncode':rc,'child_returncode':childrc,'pid':child.pid,'actual_render_status':None if render is None else render.get('status'),'error':error,'preflight':preflight,'checks':checks,'plan_sha256':sha(v.plan),'log_sha256':sha(log),'wall_seconds':time.time()-started,'SDK_starts':1,'explicit_physics_steps':0,'model_calls':0,'automatic_retries':0};(v.plan.parent/'replay05_process.private.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));return rc
if __name__=='__main__':raise SystemExit(main())
