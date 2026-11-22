from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw,ImageFont
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");d=r/"hold_replication_ablation_20261021/episodes/raise_right_free_seed102";canvas=Image.new("RGB",(1280,1020));draw=ImageDraw.Draw(canvas)
with np.load(d/"overview_frames.npz") as z:
 frames=z["frames"];times=z["time_s"]
 for k,t in enumerate([0,19.133333,20.133333,21.133333]):
  i=max(0,int(np.searchsorted(times,t,side="right")-1));x=k%2*640;y=k//2*510;canvas.paste(Image.fromarray(frames[i]),(x,y+30));draw.text((x+5,y+5),f"Original observer frame t={times[i]:.3f}s (requested {t:.3f}s)",fill="white")
canvas.save(r/"video_review/raise_right_free102_candidate_contactsheet.jpg")
