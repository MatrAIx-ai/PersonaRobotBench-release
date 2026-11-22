from pathlib import Path
import json,numpy as np
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019")
for persona in "AB":
 old=r/f"native_speaker_pose_joint_blend_20261022/episodes/task087_{persona}_blend0.75_h40_rate0.1_seed115_steps16";limited=r/f"native_speaker_budget_blend_20261022/episodes/task087_{persona}_blend0.75_budget8_seed115_steps16";unlimited=r/f"native_speaker_budget_blend_20261022/episodes/task087_{persona}_blend0.75_budget0_seed115_steps16"
 for label,a,b in [("old_vs_limited",old,limited),("same_gpu_limited_vs_unlimited",limited,unlimited)]:
  rows=[]
  for index in range(8):
   with np.load(a/"policy/inferences"/f"sensors_{index:05d}.npz") as x,np.load(b/"policy/inferences"/f"sensors_{index:05d}.npz") as y,np.load(a/"policy/inferences"/f"actions_{index:05d}.npz") as ax,np.load(b/"policy/inferences"/f"actions_{index:05d}.npz") as ay:rows.append({"query_index":index,"RGB_mean_absolute_difference_255":float(np.mean(np.abs(x["video.ego_view"].astype(float)-y["video.ego_view"].astype(float)))),"max_state_difference":max(float(np.max(np.abs(x[k]-y[k]))) for k in x.files if k.startswith("state.")),"max_decoded_action_difference":max(float(np.max(np.abs(ax[k]-ay[k]))) for k in ax.files)})
  print(persona,label,json.dumps(rows))
