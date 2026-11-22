from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");out=r/"hold_reconfirmation_20261021";scores=json.loads((out/"gesture_summary.json").read_text());canvas=Image.new("RGB",(1920,800));draw=ImageDraw.Draw(canvas)
for row,seed in enumerate([104,108]):
 name=f"confirm_right_seed{seed}_front";d=out/"episodes"/name;w=next(x for x in scores["rows"] if x["trial"]==name)["semantic_hold_window"]
 with np.load(d/"front_review_frames.npz") as z:
  fs=z["frames"];times=z["time_s"]
  for col,t in enumerate([0,w["start_s"],(w["start_s"]+w["end_s"])/2,w["end_s"]]):
   i=max(0,int(np.searchsorted(times,t,side="right")-1));x=480*col;y=400*row;canvas.paste(Image.fromarray(fs[i]).resize((480,360)),(x,y+35));draw.text((x+5,y+5),f"Seed {seed} front; actual capture {times[i]:.3f}s",fill="white");draw.text((x+5,y+20),f"Requested review time {t:.3f}s",fill="white")
canvas.save(r/"video_review/hold_reconfirmation_front_candidates.jpg")
