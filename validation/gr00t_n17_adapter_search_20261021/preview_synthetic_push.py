from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"synthetic_push_v2_20261021/episodes/push_left_joint_y0"
with np.load(d/"overview_frames.npz") as z:frames=z["frames"].copy();times=z["time_s"].copy()
im=Image.new("RGB",(1280,1000));draw=ImageDraw.Draw(im)
for k,t in enumerate([0,4.8,8,30]):
 i=int(np.argmin(abs(times-t)));x=(k%2)*640;y=(k//2)*500;im.paste(Image.fromarray(frames[i]).resize((640,480)),(x,y+20));draw.text((x+5,y+3),f"Synthetic push FAIL | t={times[i]:.2f}s",fill="white")
im.save(r/"video_review/synthetic_push_contact_preview.jpg")
