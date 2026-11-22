from pathlib import Path
import subprocess,os,json,hashlib
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");out=r/"native_minimal_render_preflight_20261022";out.mkdir(exist_ok=False);env=os.environ.copy();env.update(XDG_CACHE_HOME=str(r/"isaac-cache"),TMPDIR=str(r),PYTHONUNBUFFERED="1",OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
(out/"protocol.json").write_text(json.dumps({"scope":"Two sequential sameGPU3/seed115 native87 no-action rendering preflights. MinimalRendering constantdiffuse3; source scene/physics unchanged. No model/actions/task/persona success credit.","runner_sha256":hashlib.sha256((r/"run_native_minimal_render_episode.py").read_bytes()).hexdigest()},indent=2))
for index in [1,2]:
 d=out/f"repeat{index}";d.mkdir()
 cmd=[str(r/"isaac-env/bin/python"),str(r/"run_native_minimal_render_episode.py"),"--task","87","--persona","A","--instruction-file",str(r/"evaluation_final_100tasks_seed100_30s/instructions/task087_A_seed100.json"),"--out",str(d),"--seconds","2","--gpu","3","--seed","115","--sensor-smoke","--record-overview","--camera-aim-target",".22","-.26",".95","--camera-resolution","640","480","--camera-focal-mm","12"]
 (d/"launch.json").write_text(json.dumps(cmd,indent=2))
 with (d/"isaac.log").open("w") as log:
  try:code=subprocess.run(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
  except subprocess.TimeoutExpired:code=124
 (d/"process_exit.json").write_text(json.dumps({"returncode":code}));print(index,code,flush=True)
