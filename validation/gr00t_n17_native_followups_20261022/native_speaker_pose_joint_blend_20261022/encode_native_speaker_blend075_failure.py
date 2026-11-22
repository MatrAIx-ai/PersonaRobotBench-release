from pathlib import Path
import numpy as np,json,hashlib,bisect
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/'native_speaker_pose_joint_blend_20261022';dirs=[o/'episodes/task087_A_blend0.75_h40_rate0.1_seed115_steps16',o/'episodes/task087_B_blend0.75_h40_rate0.1_seed115_steps16'];data=[]
for d in dirs:
 with np.load(d/'overview_frames.npz') as z:data.append((z['frames'].copy(),z['time_s'].copy()))
out=r/'video_review/native_task087_blend075_repeat_press_fail_AB.mp4';font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21);w=imageio_ffmpeg.write_frames(str(out),(1280,640),fps=30,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',quality=8,macro_block_size=2,output_params=['-movflags','+faststart']);w.send(None)
for tick in range(361):
 t=tick/30;im=Image.new('RGB',(1280,640),(18,22,28));dr=ImageDraw.Draw(im);dr.text((12,8),'Native Task87 | fixed GR00T N1.7 | A: target30% / B: target70% | BOTH FAIL',font=font,fill=(255,170,150));dr.text((12,40),f'Simulation t={t:.3f}s. B: correct70% then repeats to90%. Stable housing, but no final disengagement. BOTH FAIL.',font=font,fill='white')
 for col,(fs,ts) in enumerate(data):
  i=max(0,bisect.bisect_right(ts,t)-1);im.paste(Image.fromarray(fs[i]),(col*640,100));dr.text((col*640+10,76),f'{"A" if col==0 else "B"}; original capture {ts[i]:.3f}s',font=font,fill='white')
 dr.text((12,600),'Original RGB held between capture timestamps; no retiming, action replay or new physics.',font=font,fill='white');w.send(np.asarray(im))
w.close();receipt={'scope':'Failure diagnostic only; native87 bothFAIL; A wrong orange; B first correct release then repeat90; no persona/native success credit','source_episodes':[str(d) for d in dirs],'source_sha256':{str(d/'overview_frames.npz'):hashlib.sha256((d/'overview_frames.npz').read_bytes()).hexdigest() for d in dirs},'video_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'compute_host':'CS01','presentation':'Original overviewRGB0..12s,361frames30fps, capture timestamps printed, no motion interpolation/retiming/new physics'};out.with_suffix('.provenance.json').write_text(json.dumps(receipt,indent=2));print(str(out))
