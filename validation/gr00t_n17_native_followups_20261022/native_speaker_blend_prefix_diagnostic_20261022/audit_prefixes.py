from pathlib import Path
import json,sys
repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo/"tasks"))
from painter_speaker_volume.task_logic import evaluate
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"native_speaker_pose_joint_blend_20261022/episodes/task087_B_blend0.75_h40_rate0.1_seed115_steps16"
trace=[json.loads(x) for x in (d/"native_trace.jsonl").read_text().splitlines()];criteria=json.loads((repo/"tasks/painter_speaker_volume/config/success_criteria.json").read_text());rows=[]
for i in range(1200,1441,4):
 score=evaluate(trace[:i+1],"B",criteria);rows.append({"time_s":trace[i]["time_s"],"success":score["success"],"failed_checks":[k for k,v in score["checks"].items() if not v]})
assert not any(x["success"] for x in rows)
print(json.dumps(rows,indent=2))
