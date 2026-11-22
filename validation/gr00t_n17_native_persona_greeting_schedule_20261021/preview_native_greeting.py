from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/"native_persona_greeting_20261021";im=Image.new('RGB',(1280,1000));dr=ImageDraw.Draw(im)
for row,d in enumerate(sorted((o/'episodes').iterdir())):
 for col,f in enumerate(['initial_head.png','final_head.png']):
  im.paste(Image.open(d/f).resize((320,240)),(col*320,row*250+10))
 with np.load(d/'overview_frames.npz') as z:
  for col,i in enumerate([0,-1]):im.paste(Image.fromarray(z['frames'][i]).resize((320,240)),((col+2)*320,row*250+10))
 dr.text((5,row*250),d.name,fill='white')
im.save(r/'video_review/native_greeting_first_batch.jpg')
