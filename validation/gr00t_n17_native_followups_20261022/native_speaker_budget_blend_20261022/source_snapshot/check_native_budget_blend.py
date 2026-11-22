from pathlib import Path
from types import SimpleNamespace
from collections import deque
import sys,json,tempfile,os,hashlib
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");sys.path[:0]=[str(r),"/dev/shm/personarobotbench_gr00t_20261019/repo"]
from native_budget_blend_policy import SensorPolicy
source=r/"native_speaker_pose_joint_blend_20261022/episodes/task087_B_blend0.75_h40_rate0.1_seed115_steps16/native_trace.jsonl";trace=[json.loads(s) for s in source.read_text().splitlines()];target=dict(trace[1356]["joint_targets_rad"]);obs={"robot":{"joint_names":list(target),"joint_positions_rad":list(target.values())}}
class Executor:
 def __init__(self,t,next_time,queue=()):
  self._time_s=t;self._next_action_s=next_time;self._queue=deque(queue);self.observations=SimpleNamespace(tolerance_s=1e-9);self.calls=0
 def step(self,observation,dt):
  self.calls+=1
  if self._queue:self._queue.popleft();self._next_action_s=self._time_s+1/30
  self._time_s+=dt
  return {"joint_targets_rad":dict(target),"done":False}
def fixture(root,budget,calls,t,next_time,queue=()):
 p=object.__new__(SensorPolicy);p.inference_budget=budget;p.remote=SimpleNamespace(calls=calls);p.executor=Executor(t,next_time,queue);p.hold_command=dict(target);p.budget_exhausted_at_s=None;p.out=root;p.previous=dict(target);p.target_rate_rad_s=.1;p.slew_limited=0;return p
rows=[]
with tempfile.TemporaryDirectory(dir=r) as tmp:
 root=Path(tmp)
 # Entire final30Hz target interval must finish before holding.
 p=fixture(root,8,8,11.325,34/3);first=p.step(obs,1/120);assert p.executor.calls==1 and p.budget_exhausted_at_s is None
 for _ in range(6):
  got=p.step(obs,1/120);assert got=={"joint_targets_rad":target,"done":False}
 assert p.executor.calls==1 and abs(p.budget_exhausted_at_s-34/3)<1e-9;record=json.loads((root/"inference_budget.json").read_text());assert record["held_last_applied_targets_rad"]==target and record["model_inferences"]==8;rows.append("no early stop; exact boundary hold; no new target or executor/model request; physics doneFalse")
 p=fixture(root,8,8,11.3,11.3,[target]);p.step(obs,1/120);assert p.executor.calls==1 and p.budget_exhausted_at_s is None;rows.append("remaining final decoded step is consumed before stopping")
 p=fixture(root,8,7,11.3,11.3);p.step(obs,1/120);assert p.executor.calls==1 and p.budget_exhausted_at_s is None;rows.append("below-budget execution continues")
 p=fixture(root,0,8,11.3,11.3)
 for _ in range(6):p.step(obs,1/120)
 assert p.executor.calls==6 and p.budget_exhausted_at_s is None;rows.append("zero budget leaves original unlimited execution active")
 for bad in ["-1","8.0","nan","true","+8"]:
  os.environ["PRB_GR00T_INFERENCE_BUDGET"]=bad
  try:SensorPolicy(None,url="http://127.0.0.1:1",out=root,seed=0)
  except ValueError:pass
  else:raise AssertionError("invalid budget accepted")
 rows.append("invalid budgets rejected before network/model setup")
result={"scope":"Pure controller timing fixtures with one archived native command, no robot playback or physical/task/persona success. Full final action interval, queued step completion, unchanged hold targets, disabled-budget behavior and invalid input verified.","passed":True,"checks":rows,"source_trace":str(source),"source_trace_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"adapter_sha256":hashlib.sha256((r/"native_budget_blend_policy.py").read_bytes()).hexdigest()};(r/"native_budget_blend_checks.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
