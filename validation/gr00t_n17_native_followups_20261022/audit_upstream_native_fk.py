from pathlib import Path
import json,sys,hashlib,xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path.insert(0,str(repo))
from persona_robot_bench.kinematics import KinematicModel
native=next((r/"native_canonical_wrist_pairs_20261022/episodes").glob("*/kinematics.json"));model=KinematicModel.load(native)
up=r/"upstream_wbc_source/decoupled_wbc/control/robot_model/model_data/g1/g1_29dof_with_hand.urdf"
joints={j.find("child").attrib["link"]:j for j in E.parse(up).getroot().findall("joint")}
def fk(q,link):
 if link=="pelvis":return np.eye(4)
 j=joints[link];t=np.eye(4);origin=j.find("origin")
 if origin is not None:
  t[:3,3]=np.fromstring(origin.attrib.get("xyz","0 0 0"),sep=" ");t[:3,:3]=Rotation.from_euler("xyz",np.fromstring(origin.attrib.get("rpy","0 0 0"),sep=" ")).as_matrix()
 a=np.eye(4)
 if j.attrib["type"] in ["revolute","continuous"]:a[:3,:3]=Rotation.from_rotvec(np.fromstring(j.find("axis").attrib["xyz"],sep=" ")*q.get(j.attrib["name"],0)).as_matrix()
 return fk(q,j.find("parent").attrib["link"])@t@a
names=[n for n,j in model.joints.items() if j["type"]=="revolute"];low,high=model.limits(names);rng=np.random.default_rng(120);rows=[]
for i in range(101):
 values=np.zeros(len(names)) if i==0 else rng.uniform(low,high);q=dict(zip(names,values))
 for side in ["left","right"]:
  for suffix in ["wrist_yaw_link","hand_palm_link","hand_index_1_link","hand_middle_1_link","hand_thumb_2_link"]:
   link=side+"_"+suffix;a=model.fk(q,link);b=fk(q,link);rows.append({"fixture":i,"link":link,"position_error_m":float(np.linalg.norm(a[:3,3]-b[:3,3])),"rotation_error_rad":float(Rotation.from_matrix(a[:3,:3]@b[:3,:3].T).magnitude())})
summary={"scope":"Read-only FK comparison against related official WBC URDF;101 static numerical configurations, never played in simulator, not task trials or training-contract proof.","upstream_commit":"45c03facbf848e0c743091b7d9c17952096ff908","urdf_sha256":hashlib.sha256(up.read_bytes()).hexdigest(),"native_sha256":hashlib.sha256(native.read_bytes()).hexdigest(),"per_link":{link:{"max_position_error_m":max(x["position_error_m"] for x in rows if x["link"]==link),"max_rotation_error_rad":max(x["rotation_error_rad"] for x in rows if x["link"]==link)} for link in sorted({x["link"] for x in rows})},"rows":rows}
o=r/"upstream_alignment_audit_20261022/fk_comparison.json";o.write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!="rows"},indent=2))
