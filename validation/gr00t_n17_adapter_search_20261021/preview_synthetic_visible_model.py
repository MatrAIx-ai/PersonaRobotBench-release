from pathlib import Path
import numpy as np
from PIL import Image
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"synthetic_push_visible_20261021/episodes/push_left_joint_y0"
with np.load(d/"policy/inferences/sensors_00000.npz") as z:Image.fromarray(z["video.ego_view"][0,-1]).save(r/"video_review/synthetic_visible_model_first.png")
