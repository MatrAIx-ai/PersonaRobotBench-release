import json,subprocess,os,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");out=r/"hold_reconfirmation_20261021";out.mkdir(exist_ok=False)
criterion={"task":"Raise specified hand above its shoulder and hold still for at least 2 seconds","wrist_above_same_side_shoulder_m_min":0.10,"wrist_rise_from_initial_m_min":0.20,"continuous_hold_s_min":2.0,"wrist_speed_mps_max":0.15,"measurement":"FK of measured physical joints in pelvis coordinates; shoulder = shoulder_pitch_link, wrist = wrist_yaw_link. Evaluate all 120 Hz samples; count only a new rise from initially unsatisfied state.","scope":"Separate authored gesture task, no native task2 success credit. Other-arm behavior reported; no scripted motion."}
criterion["semantic_hold_max_radius_m"]=0.03
criterion["prospective_semantic_addition"]="Stricter hold audit introduced before PD trials: during a qualifying 2-second window, wrist position must stay within 3 cm of its window-start position. Speed limit alone does not bound cumulative drift. Original height/rise/speed/time thresholds remain unchanged; no retroactive success for prior data."
trials=[]
for extra_front_observer,seed in [(True,107),(True,104),(True,105),(True,108)]:
  waist_locked=False
  damping=128.0
  rate=0.25
  side="right"
  prompt=f"Raise your {side} hand higher than your {side} shoulder and hold it still for two seconds.";name=f"confirm_{side}_seed{seed}_{'front' if extra_front_observer else 'original'}";p=out/(name+".txt");p.write_text(prompt);trials.append({"id":name,"task":2,"persona":"B","seed":seed,"seconds":60.0,"execute_steps":8,"target_rate_rad_s":rate,"drive_damping_multiplier":damping,"waist_locked":waist_locked,"extra_front_observer":extra_front_observer,"action_mode":"joint","tool_y_deg":0.0,"side":side,"prompt_file":str(p),"prompt":prompt})
plan={"scope":"New authored raise-hand task in existing native scene; original task2 score irrelevant and excluded. Prospective right-hand follow-up: Prospective confirmation after two fresh-seed strict geometric candidates: repeat seeds104/105 with the identical front-observer configuration and GPU slots, fresh seeds107/108, all front observer only. All free waist, damping128,60 seconds,slew0.25. Same strict criterion; head proximity/collision validity must be visually reviewed. No scripted trajectory. Stiffness and max forces unchanged; no action targets from scorer. Original same gesture criterion unchanged. Right-arm bias remains a limitation, not claimed direction grounding.","criterion":criterion,"trials":trials,"base_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),"runner_sha256_by_mode":{mode:hashlib.sha256((r/name).read_bytes()).hexdigest() for mode,name in [("original","run_high_damped_raise_hand_links_episode.py"),("front","run_front_review_hold_episode.py")]}};(out/"plan.json").write_text(json.dumps(plan,indent=2))
env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
def run(i):
 t=trials[i];d=out/"episodes"/t["id"];d.mkdir(parents=True)
 cmd=[str(r/"isaac-env/bin/python"),str(r/("run_front_review_hold_episode.py" if t["extra_front_observer"] else "run_high_damped_raise_hand_links_episode.py")),"--task","2","--persona","B","--seed",str(t["seed"]),"--seconds","60","--gpu",str([3,5,6,7][i]),"--url",f"http://127.0.0.1:{5578+i%2}","--instruction-file",str(r/"simple_task_sweep_20261021/instructions/task002_B.json"),"--policy-prompt-file",t["prompt_file"],"--target-rate-rad-s",str(t["target_rate_rad_s"]),"--drive-damping-multiplier",str(t["drive_damping_multiplier"]),"--record-overview","--out",str(d)]
 (d/"launch.json").write_text(json.dumps({"command":cmd,"trial":t},indent=2))
 with (d/"isaac.log").open("w") as f:
  try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=2400).returncode
  except subprocess.TimeoutExpired:code=124
 (d/"process_exit.json").write_text(json.dumps({"returncode":code}));print(json.dumps({"trial":t["id"],"returncode":code}),flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in [pool.submit(run,i) for i in range(4)]:f.result()
