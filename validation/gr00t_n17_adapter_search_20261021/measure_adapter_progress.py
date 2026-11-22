import json,math
from pathlib import Path
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"adapter_exploration_20261021";rows=[]
for d in sorted((out/"episodes").glob("*")):
 if not (d/"native_score.json").exists():continue
 init=json.loads((d/"initial_object_state.json").read_text());end=json.loads((d/"final_object_state.json").read_text());sample=json.loads((d/"object_motion.json").read_text());score=json.loads((d/"native_score.json").read_text());metrics={}
 for name,a in init.items():
  if "position" not in a:continue
  p=a["position"];positions=[x["objects"][name]["position"] for x in sample if name in x["objects"]]
  metrics[name]={"initial_position":p,"final_position":end[name]["position"],"final_displacement_m":math.dist(p,end[name]["position"]),"maximum_displacement_m":max([math.dist(p,q) for q in positions],default=0)}
 rows.append({"trial":d.name,"native_success":score["success"],"initial_native_success":json.loads((d/"initial_native_score.json").read_text())["success"],"objects":metrics})
(out/"object_progress.json").write_text(json.dumps(rows,indent=2)+"\n");print(json.dumps(rows,indent=2))
