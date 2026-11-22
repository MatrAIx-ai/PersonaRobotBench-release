from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"hold_reconfirmation_20261021/episodes/confirm_right_seed104_front";w=json.loads((d/"native_physical_hold_analysis.json").read_text())["qualifying_window"]
with np.load(d/"front_review_frames.npz") as z:
 times=z["time_s"];ids=np.where((times>=w["start_s"]-.267)&(times<=w["end_s"]+.267))[0];n=len(ids);im=Image.new("RGB",(1600,330*((n+4)//5)));draw=ImageDraw.Draw(im)
 for k,i in enumerate(ids):
  x=k%5*320;y=k//5*330;frame=Image.fromarray(z["frames"][i]).crop((160,180,480,480));im.paste(frame,(x,y+30));draw.text((x+4,y+5),f"Original front t={times[i]:.3f}s",fill="white")
im.save(r/"video_review/reconfirmed_seed104_hold_window_front_all.jpg");print("review frames",n)
