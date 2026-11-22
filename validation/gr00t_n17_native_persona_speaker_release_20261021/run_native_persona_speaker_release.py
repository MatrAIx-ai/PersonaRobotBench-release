from pathlib import Path
import os,json,subprocess
from concurrent.futures import ThreadPoolExecutor
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");o=r/"native_persona_speaker_release_20261021";p=json.loads((o/"protocol.json").read_text());env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
def run(t):
 d=o/"episodes"/t["id"];d.mkdir(parents=True,exist_ok=False)
 cmd=[str(r/"isaac-env/bin/python"),str(r/"run_native_speaker_release_episode.py"),"--task","87","--persona",t["persona"],"--instruction-file",str(r/"evaluation_final_100tasks_seed100_30s/instructions"/f"task087_{t['persona']}_seed100.json"),"--out",str(d),"--seconds","12","--gpu",str(t["gpu"]),"--seed","116","--url",f"http://127.0.0.1:{t['port']}","--execute-steps","8","--target-rate-rad-s",str(t["target_rate_rad_s"]),"--policy-prompt-file",t["prompt_file"],"--release-prompt-at-s",str(t["release_prompt_at_s"]),"--action-mode",t["action_mode"],"--tool-y-deg",str(t["tool_y_deg"]),"--record-overview","--camera-aim-target",".22","-.26",".95","--camera-resolution","640","480","--camera-focal-mm","12"]
 (d/"launch.json").write_text(json.dumps(cmd,indent=2))
 with (d/"isaac.log").open("w") as f:
  try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1800).returncode
  except subprocess.TimeoutExpired:code=124
 (d/"process_exit.json").write_text(json.dumps({"returncode":code}));print(t["id"],code,flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,p["trials"]))
