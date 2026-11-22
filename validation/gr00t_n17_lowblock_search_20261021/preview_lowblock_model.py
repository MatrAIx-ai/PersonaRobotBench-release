from pathlib import Path
import numpy as np
from PIL import Image
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"synthetic_lowblock_v2_20261021/episodes/lowblock_joint_rate1.0"
with np.load(d/"policy/inferences/sensors_00000.npz") as z:Image.fromarray(z["video.ego_view"][0,-1]).save(r/"video_review/lowblock_model_first.png")
