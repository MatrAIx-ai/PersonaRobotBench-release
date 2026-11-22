import json,os,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");out=r/"synthetic_push_visible_20261021";out.mkdir(exist_ok=True)
trials=[]
# Predeclared standalone criterion, not a modification of native task scoring.
criterion={"forward_displacement_m_min":0.05,"lateral_displacement_m_max":0.10,"height_deviation_m_max":0.02,"upright_tilt_deg_max":30,"note":"At final time, relative to measured initial cup pose. Native benchmark score remains separate."}
for x,label in [(-0.18,"left")]:
 for mode,y in [("joint",0),("joint",-90),("eef_ik_position",0),("eef_ik_position",-90)]:
  name=f"push_{label}_{mode}_y{y}";layout={"scope":"Authored synthetic push task, not original task 2","initial_positions":{"glass":[x,-0.49,0.79]},"criterion":criterion};lp=out/(name+"_layout.json");lp.write_text(json.dumps(layout,indent=2))
  prompt="Push the drinking glass forward away from your body along the tabletop. Keep the glass upright. Do not lift it.";pp=out/(name+"_prompt.txt");pp.write_text(prompt)
  trials.append({"id":name,"action_mode":mode,"tool_y_deg":y,"layout":str(lp),"prompt_file":str(pp),"prompt":prompt,"layout_sha256":hashlib.sha256(lp.read_bytes()).hexdigest()})
plan={"scope":"Synthetic in-reach push experiments; all native benchmark scores excluded from success counts here","trials":trials,"criterion":criterion,"runner_sha256":hashlib.sha256((r/"run_synthetic_push_visible_episode.py").read_bytes()).hexdigest(),"base_commit":"208ca391a872faf9487bf7e20d58470d64410003"};(out/"plan.json").write_text(json.dumps(plan,indent=2))
env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
def worker(i):
 for t in trials[i::2]:
  d=out/"episodes"/t["id"];d.mkdir(parents=True,exist_ok=False)
  cmd=[str(r/"isaac-env/bin/python"),str(r/"run_synthetic_push_visible_episode.py"),"--task","2","--persona","B","--seed","100","--seconds","30","--gpu",str([5,7][i]),"--url",f"http://127.0.0.1:{5578+i%2}","--instruction-file",str(r/"simple_task_sweep_20261021/instructions/task002_B.json"),"--policy-prompt-file",t["prompt_file"],"--synthetic-initial-layout",t["layout"],"--action-mode",t["action_mode"],"--tool-y-deg",str(t["tool_y_deg"]),"--camera-resolution","640","480","--camera-focal-mm","12","--record-overview","--out",str(d)]
  (d/"launch.json").write_text(json.dumps({"command":cmd,"trial":t},indent=2))
  with (d/"isaac.log").open("w") as f:
   try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=2400).returncode
   except subprocess.TimeoutExpired:code=124
  (d/"process_exit.json").write_text(json.dumps({"returncode":code}));print(json.dumps({"trial":t["id"],"returncode":code}),flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
 for f in [pool.submit(worker,i) for i in range(2)]:f.result()
