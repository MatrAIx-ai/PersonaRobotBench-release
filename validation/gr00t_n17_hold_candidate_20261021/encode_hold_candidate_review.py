import sys,json,hashlib,bisect
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
folder=Path(sys.argv[1]);out=Path(sys.argv[2]);title=sys.argv[3];out.parent.mkdir(exist_ok=True,parents=True)
physical=json.loads((folder/"native_physical_hold_analysis.json").read_text());window=physical["qualifying_window"];assert physical["native_physical_semantic_success"] and window
p=folder/"overview_frames.npz"
with np.load(p,allow_pickle=False) as z:frames=z["frames"].copy();times=z["time_s"].copy()
report=json.loads((folder/"report.json").read_text());score=json.loads(Path(sys.argv[4]).read_text());row=next(x for x in score["rows"] if x["trial"]==folder.name);duration=report["seconds"];font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
w=imageio_ffmpeg.write_frames(str(out),(960,840),fps=30,codec="libx264",pix_fmt_in="rgb24",pix_fmt_out="yuv420p",quality=8,macro_block_size=2,output_params=["-movflags","+faststart"]);w.send(None)
for tick in range(450,751):
 t=tick/30;i=max(0,bisect.bisect_right(times,t)-1);im=Image.new("RGB",(960,840),(17,21,28));draw=ImageDraw.Draw(im);draw.text((12,10),title,font=font,fill="white");draw.text((12,38),f"Sim {t:.2f}s | capture {times[i]:.3f}s | synthetic result: {row['success']}",font=font,fill="white");im.paste(Image.fromarray(frames[i]).resize((960,720)),(0,100));draw.text((12,66),f"Physical qualifying window: {window['start_s']:.3f} to {window['end_s']:.3f} s",font=font,fill=(120,255,160));draw.rectangle((1,99,958,821),outline=(70,220,110) if window["start_s"]<=t<=window["end_s"] else (100,110,120),width=3);w.send(np.asarray(im))
w.close()
receipt={"source_episode":str(folder),"compute_host":"CS01","source_commit":report["benchmark_commit"],"video_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"source_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"recorded_times_s":times.tolist(),"presentation":"Original observer RGB excerpt at simulation seconds15..25 inclusive,301 presentation frames at30fps. Sparse source captures held, capture time printed. Green border marks native physical-window time, not interpolated imagery. No time scaling/new physics/trajectory interpolation.","native_success_excluded":report["native_task_success"],"synthetic_result":row,"native_physical_result":physical,"candidate_review_status":"Geometric pass audited; restart, new-seed and front-view geometry review pending","score_file_sha256":hashlib.sha256(Path(sys.argv[4]).read_bytes()).hexdigest(),"synthetic_layout":report.get("synthetic_initial_layout")}
out.with_suffix(".provenance.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps({"video":str(out),"bytes":out.stat().st_size}))
