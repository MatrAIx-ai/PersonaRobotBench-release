import json,os,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");out=r/"synthetic_lowblock_directional_20261021";out.mkdir(exist_ok=False)
criterion={"requested_side_displacement_m_min":0.05,"forward_deviation_m_max":0.10,"height_deviation_m_max":0.02,"upright_tilt_deg_max":30,"direction_convention":"robot faces +Y, robot left = -X, robot right = +X","scope":"New prospective directional push task; all four future rollouts use this criterion. Earlier forward-push failures stay failures."}
trials=[]
for side,seed in [("left",100),("right",100),("left",101),("right",101)]:
 mode,rate="eef_ik_position",1.0
 name=f"push_{side}_seed{seed}";layout={"scope":"Authored red low block on existing table; not glass benchmark", "geometry":{"size_m":[0.08,0.08,0.04],"mass_kg":0.1},"initial_positions":{"glass":[-0.18,-0.49,0.742]},"criterion":criterion};lp=out/(name+"_layout.json");lp.write_text(json.dumps(layout,indent=2));prompt=f"Push the red block to your {side} along the tabletop. Keep it flat on the table.";pp=out/(name+"_prompt.txt");pp.write_text(prompt)
 trials.append({"id":name,"task":2,"persona":"B","seed":seed,"side":side,"seconds":30.0,"execute_steps":8,"target_rate_rad_s":rate,"action_mode":"joint" if mode=="no_action" else mode,"tool_y_deg":0,"no_action":mode=="no_action","layout":str(lp),"layout_sha256":hashlib.sha256(lp.read_bytes()).hexdigest(),"prompt_file":str(pp),"prompt":prompt})
plan={"scope":"New authored low-block push task; two directions x two seeds; prior same-layout no-action control reported separately. Native benchmark score excluded.","criterion":criterion,"trials":trials,"runner_sha256":hashlib.sha256((r/"run_synthetic_lowblock_episode.py").read_bytes()).hexdigest(),"base_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()};(out/"plan.json").write_text(json.dumps(plan,indent=2))
env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
def run(i):
 t=trials[i];d=out/"episodes"/t["id"];d.mkdir(parents=True)
 cmd=[str(r/"isaac-env/bin/python"),str(r/"run_synthetic_lowblock_episode.py"),"--task","2","--persona","B","--seed",str(t["seed"]),"--seconds","30","--gpu",str([3,5,6,7,1][i]),"--url",f"http://127.0.0.1:{5578+i%2}","--instruction-file",str(r/"simple_task_sweep_20261021/instructions/task002_B.json"),"--policy-prompt-file",t["prompt_file"],"--synthetic-initial-layout",t["layout"],"--action-mode",t["action_mode"],"--target-rate-rad-s",str(t["target_rate_rad_s"]),"--camera-resolution","640","480","--camera-focal-mm","12","--record-overview","--out",str(d)]
 if t["no_action"]:cmd.append("--sensor-smoke")
 (d/"launch.json").write_text(json.dumps({"command":cmd,"trial":t},indent=2))
 with (d/"isaac.log").open("w") as f:
  try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=2400).returncode
  except subprocess.TimeoutExpired:code=124
 (d/"process_exit.json").write_text(json.dumps({"returncode":code}));print(json.dumps({"trial":t["id"],"returncode":code}),flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in [pool.submit(run,i) for i in range(4)]:f.result()
