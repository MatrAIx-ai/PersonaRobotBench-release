from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");names=["task002_B_joint_minus90","task002_B_joint_wide","task002_B_joint_external","task011_B_joint_minus90"];im=Image.new("RGB",(1280,1020));draw=ImageDraw.Draw(im)
for k,name in enumerate(names):
 d=r/"adapter_exploration_20261021/episodes"/name
 with np.load(d/"policy/inferences/sensors_00000.npz") as z:a=z["video.ego_view"][0,-1]
 x=k%2*640;y=k//2*510;im.paste(Image.fromarray(a).resize((640,480)),(x,y+30));draw.text((x+5,y+5),name+" first model input",fill="white")
im.save(r/"video_review/native_initial_visibility.jpg")
