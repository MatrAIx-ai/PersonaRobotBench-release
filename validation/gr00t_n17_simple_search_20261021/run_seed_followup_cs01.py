import copy,importlib.util,json,os,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");first=r/"simple_task_sweep_20261021";out=r/"simple_seed_sweep_20261021"
summary=json.loads((first/"summary.json").read_text());assert summary["status"]=="complete" and summary["successes"]==0
spec=importlib.util.spec_from_file_location("simple_sweep",repo/"scripts/sweep_gr00t_n17_simple.py");module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
original=json.loads((first/"plan.json").read_text());trials=[]
for seed in [101,102]:
 for t in original["trials"]:
  if "_short_h8_rate2_s30_" in t["id"]:
   v=copy.deepcopy(t);v["seed"]=seed;v["id"]=v["id"].replace("seed100",f"seed{seed}");trials.append(v)
assert len(trials)==4
out.mkdir(exist_ok=True);plan={**original,"scope":"Exploratory random-seed follow-up after zero successes in the 12-condition prompt/control sweep. Same short prompt and h8/rate2/30s; two additional seeds; excluded from the original benchmark rates.","trials":trials,"selection_rule":"Predeclared seed diversification after 0/12; seeds 101 and 102 for each task. No scene/scorer changes."};module.atomic_json(out/"plan.json",plan)
env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
def worker(index):
 t=trials[index];d=out/"episodes"/t["id"];d.mkdir(parents=True,exist_ok=False);gpu=[3,5,6,7][index]
 cmd=[str(r/"isaac-env/bin/python"),str(repo/"scripts/run_gr00t_n17_episode.py"),"--task",str(t["task"]),"--persona","B","--seed",str(t["seed"]),"--seconds",str(t["seconds"]),"--gpu",str(gpu),"--url",f"http://127.0.0.1:{5578+index%2}","--instruction-file",t["instruction_file"],"--policy-prompt-file",t["prompt_file"],"--execute-steps","8","--target-rate-rad-s","2","--out",str(d)]
 module.atomic_json(d/"launch.json",{"command":cmd,"gpu":gpu,"trial":t})
 with (d/"isaac.log").open("w") as log:
  try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
  except subprocess.TimeoutExpired:code=124
 module.atomic_json(d/"process_exit.json",{"returncode":code});print(json.dumps({"trial":t["id"],"returncode":code}),flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
 fs=[pool.submit(worker,i) for i in range(4)]
 for f in fs:f.result()
module.report(out,plan)
