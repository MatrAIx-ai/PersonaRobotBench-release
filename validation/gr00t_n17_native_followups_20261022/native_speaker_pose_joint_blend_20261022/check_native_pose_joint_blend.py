from pathlib import Path
import sys,json,os,hashlib,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");repo=Path("/dev/shm/personarobotbench_gr00t_20261019/repo");sys.path[:0]=[str(r),str(repo)]
from persona_robot_bench.kinematics import KinematicModel
from persona_robot_bench.gr00t_n17.policy import JointDecoder as Baseline,JOINT_GROUPS,HAND
from native_pose_joint_blend_policy import JointDecoder as Derived
source=r/"native_speaker_h40_sampler16_rates_20261022/episodes/task087_A_pose_h40_rate0.1_seed115_steps16";model=KinematicModel.load(source/"kinematics.json");rows=[]
for index in [0,3,6]:
 sf=source/"policy/inferences"/f"sensors_{index:05d}.npz";af=sf.with_name(f"actions_{index:05d}.npz")
 with np.load(sf) as z:q={n:float(z["state."+key][0,0,j]) for key,names in JOINT_GROUPS.items() for j,n in enumerate(names)}
 with np.load(af) as z:actions={k:z[k].copy() for k in z.files}
 snapshot={k:v.copy() for k,v in actions.items()};obs={"robot":{"joint_names":list(q),"joint_positions_rad":list(q.values())}};names=list(q)
 joint=Baseline(model,names,action_mode="joint",tool_y_deg=-90,execute_steps=40)(actions,obs);pose=Baseline(model,names,action_mode="eef_ik_pose",tool_y_deg=-90,execute_steps=40)(actions,obs);results={}
 for weight in [0,.5,.75,1]:
  os.environ["PRB_GR00T_POSE_WEIGHT"]=str(weight);decoder=Derived(model,names,action_mode="eef_ik_pose",tool_y_deg=-90,execute_steps=40);targets=decoder(actions,obs);assert len(targets)==40
  if weight==0:assert targets==joint
  if weight==1:assert targets==pose
  ordered=decoder.names;low,high=model.limits(ordered);array=np.array([[t[n] for n in ordered] for t in targets]);assert np.isfinite(array).all() and np.all(array>=low-1e-10) and np.all(array<=high+1e-10)
  for target,joint_target in zip(targets,joint):assert all(target[n]==joint_target[n] for side in HAND for n in HAND[side])
  assert all(np.array_equal(actions[k],v) for k,v in snapshot.items());results[str(weight)]={"finite_native_bounds":True,"hands_unchanged":True,"raw_model_actions_unchanged":True}
 rows.append({"source_input":str(sf),"source_sha256":hashlib.sha256(sf.read_bytes()).hexdigest(),"source_actions_sha256":hashlib.sha256(af.read_bytes()).hexdigest(),"weight0_exact_original_joint":True,"weight1_exact_original_fullpose":True,"weights":results})
for bad in ["nan","inf","-0.1","1.1"]:
 os.environ["PRB_GR00T_POSE_WEIGHT"]=bad
 try:Derived(model,names)
 except ValueError:pass
 else:raise AssertionError("accepted invalid weight"+bad)
result={"scope":"3 archived-native numerical adapter fixtures, no simulation playback or motion/task/persona success. Original production policy file preserved. Endpoint parity, joint limits, hand/output nonmutation and invalid configuration checked.","passed":True,"rows":rows,"invalid_values_rejected":["nan","inf","-0.1","1.1"],"source_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [repo/"persona_robot_bench/gr00t_n17/policy.py",r/"native_pose_joint_blend_policy.py",r/"run_native_pose_joint_blend_episode.py"]}};(r/"native_pose_joint_blend_checks.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
