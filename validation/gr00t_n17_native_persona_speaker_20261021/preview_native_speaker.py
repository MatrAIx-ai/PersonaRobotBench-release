from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/'native_persona_speaker_20261021';im=Image.new('RGB',(1600,1000));dr=ImageDraw.Draw(im)
for row,d in enumerate(sorted((o/'episodes').iterdir())):
 with np.load(d/'overview_frames.npz') as z:
  for col,t in enumerate([0,1,2,4,12]):
   i=max(0,int(np.searchsorted(z['time_s'],t,side='right')-1));im.paste(Image.fromarray(z['frames'][i]).resize((320,240)),(col*320,row*250+10));dr.text((col*320+2,row*250),f'{d.name} t={z["time_s"][i]:.2f}',fill='white')
im.save(r/'video_review/native_speaker_first_batch.jpg')
