import copy,importlib.util,json,os,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");out=r/"adapter_exploration_20261021"
spec=importlib.util.spec_from_file_location("sweep",repo/"scripts/sweep_gr00t_n17_simple.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=json.loads((r/"simple_task_sweep_20261021/plan.json").read_text());trials=[]
variants=[("joint_minus90","joint",-90,"head",320,240,None),("joint_plus90","joint",90,"head",320,240,None),("position_native","eef_ik_position",0,"head",320,240,None),("position_minus90","eef_ik_position",-90,"head",320,240,None),("pose_minus90","eef_ik_pose",-90,"head",320,240,None),("joint_external","joint",-90,"overview",320,240,None),("position_external","eef_ik_position",-90,"overview",320,240,None),("joint_wide","joint",-90,"head",640,480,12)]
for t in base["trials"]:
 if "_short_h8_rate2_s30_" not in t["id"]:continue
 for name,mode,y,view,w,h,focal in variants:
  v=copy.deepcopy(t);v.update(id=f"task{t['task']:03d}_B_{name}",action_mode=mode,tool_y_deg=y,camera_view=view,camera_resolution=[w,h],camera_focal_mm=focal);trials.append(v)
out.mkdir(exist_ok=True);plan={**base,"scope":"Unchanged frozen model; exploratory tool-frame, neural EEF IK and camera controls. Native task layouts and scoring unchanged. Separate from original benchmark.","benchmark_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),"trials":trials};m.atomic_json(out/"plan.json",plan)
env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
def run(t,gpu,port,smoke=False):
 d=out/("smoke" if smoke else "episodes")/t["id"];d.mkdir(parents=True,exist_ok=True)
 cmd=[str(r/"isaac-env/bin/python"),str(repo/"scripts/run_gr00t_n17_episode.py"),"--task",str(t["task"]),"--persona","B","--seed","100","--seconds","3" if smoke else "30","--gpu",str(gpu),"--url",f"http://127.0.0.1:{port}","--instruction-file",t["instruction_file"],"--policy-prompt-file",t["prompt_file"],"--execute-steps","8","--target-rate-rad-s","2","--tool-y-deg",str(t["tool_y_deg"]),"--action-mode",t["action_mode"],"--camera-view",t["camera_view"],"--camera-resolution",*[str(x) for x in t["camera_resolution"]],"--record-overview","--out",str(d)]
 if t["camera_focal_mm"]:cmd.extend(["--camera-focal-mm",str(t["camera_focal_mm"])])
 m.atomic_json(d/"launch.json",{"command":cmd,"trial":t})
 with (d/"isaac.log").open("w") as log:
  try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2400).returncode
  except subprocess.TimeoutExpired:code=124
 m.atomic_json(d/"process_exit.json",{"returncode":code});print(json.dumps({"trial":t["id"],"smoke":smoke,"returncode":code}),flush=True)
 return code
assert run(trials[11],3,5578,True)==0,"Smoke failed; batch not launched"
def worker(i):
 for t in trials[i::4]:run(t,[3,5,6,7][i],5578+i%2)
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in [pool.submit(worker,i) for i in range(4)]:f.result()
m.report(out,plan)
