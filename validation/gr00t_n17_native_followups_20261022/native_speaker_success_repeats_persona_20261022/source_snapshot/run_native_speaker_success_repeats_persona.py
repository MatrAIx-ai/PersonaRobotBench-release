from pathlib import Path
import json,os,subprocess
from concurrent.futures import ThreadPoolExecutor
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");o=r/"native_speaker_success_repeats_persona_20261022";p=json.loads((o/'protocol.json').read_text());env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/'isaac-cache'),TMPDIR=str(r),PYTHONUNBUFFERED='1',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
def run(t):
 d=o/'episodes'/t['id'];d.mkdir(parents=True,exist_ok=False)
 cmd=[str(r/'isaac-env/bin/python'),str(r/t['runner']),'--task',str(t['task']),'--persona',t['persona'],'--instruction-file',str(r/'evaluation_final_100tasks_seed100_30s/instructions'/f"task{t['task']:03d}_{t['persona']}_seed100.json"),'--out',str(d),'--seconds',str(t['seconds']),'--gpu',str(t['gpu']),'--seed',str(t['seed']),'--url',t['url'],'--execute-steps',str(t['execute_steps']),'--target-rate-rad-s',str(t['target_rate_rad_s']),'--action-mode',t['action_mode'],'--tool-y-deg',str(t['tool_y_deg']),'--policy-prompt-file',t['prompt_file'],'--record-overview','--camera-aim-target',*[str(x) for x in t['camera_aim']],'--camera-resolution','640','480','--camera-focal-mm',str(t['camera_focal_mm'])]
 (d/'launch.json').write_text(json.dumps(cmd,indent=2))
 (d/'launch_environment.json').write_text(json.dumps({'PRB_GR00T_POSE_WEIGHT':str(t['pose_weight']),'PRB_GR00T_INFERENCE_BUDGET':str(t['inference_budget'])},indent=2))
 with (d/'isaac.log').open('w') as f:
  try:code=subprocess.run(cmd,cwd=repo,env={**env,"PRB_GR00T_POSE_WEIGHT":str(t["pose_weight"]),"PRB_GR00T_INFERENCE_BUDGET":str(t["inference_budget"]),"PRB_RENDER_RESET":"0"},stdout=f,stderr=subprocess.STDOUT,timeout=2400).returncode
  except subprocess.TimeoutExpired:code=124
 (d/'process_exit.json').write_text(json.dumps({'returncode':code}));print(t['id'],code,flush=True)
def run_gpu(group):
 for trial in group:run(trial)
groups=[[t for t in p['trials'] if t['gpu']==gpu] for gpu in sorted({t['gpu'] for t in p['trials']})]
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run_gpu,groups))
