import sys,json,bisect,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
folder=Path(sys.argv[1]);out=Path(sys.argv[2]);native=json.loads((folder/"native_physical_hold_analysis.json").read_text());window=native["qualifying_window"];assert native["native_physical_semantic_success"] and window
report=json.loads((folder/"report.json").read_text());a=folder/"front_review_frames.npz";b=folder/"overview_frames.npz"
with np.load(a) as z:front=z["frames"].copy();times=z["time_s"].copy()
with np.load(b) as z:rear=z["frames"].copy();assert np.array_equal(times,z["time_s"])
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",22);out.parent.mkdir(parents=True,exist_ok=True)
writer=imageio_ffmpeg.write_frames(str(out),(1600,800),fps=30,codec="libx264",pix_fmt_in="rgb24",pix_fmt_out="yuv420p",quality=8,macro_block_size=2,output_params=["-movflags","+faststart"]);writer.send(None)
for tick in range(751):
 t=tick/30;i=max(0,bisect.bisect_right(times,t)-1);im=Image.new("RGB",(1600,800),(17,21,28));draw=ImageDraw.Draw(im)
 draw.text((15,8),f"Frozen GR00T N1.7 | {folder.name} | strict positional-hold candidate",font=font,fill="white");draw.text((15,38),f"Simulation {t:.3f}s | original camera capture {times[i]:.3f}s | front (left), overview (right)",font=font,fill="white");draw.text((15,68),f"Physical hold {window['start_s']:.3f}-{window['end_s']:.3f}s | max radius {window['max_radius_m']*100:.3f}cm | max speed {window['max_speed_mps']:.3f}m/s",font=font,fill=(140,245,160))
 im.paste(Image.fromarray(front[i]).resize((800,600)),(0,125));im.paste(Image.fromarray(rear[i]).resize((800,600)),(800,125));draw.rectangle((1,124,1598,727),outline=(60,220,110) if window["start_s"]<=t<=window["end_s"] else (100,110,120),width=4);draw.text((15,748),"Original recorded RGB held between captures; no new physics/interpolation. Wrist position only; confirmation pending.",font=font,fill="white");writer.send(np.asarray(im))
writer.close();receipt={"source_episode":str(folder),"compute_host":"CS01","source_commit":report["benchmark_commit"],"model_revision":"2fc962b973bccdd5d8ce4f67cc63b264d6886495","video_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"source_camera_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a,b]},"native_physical_result":native,"collision_setting":report.get("collision_settings"),"presentation":"Original front/overview RGB, simulation0..25s inclusive,751frames at30fps. Captured frames held, timestamps printed. Green border marks actual120Hz measured qualifying interval, not synthesized motion. No time scaling/new simulation.","interpretation":"Strict geometric wrist-positional candidate; baseline self-collisions disabled, repeatability review pending. Fingers and other arm can move."};out.with_suffix(".provenance.json").write_text(json.dumps(receipt,indent=2));print(json.dumps({"video":str(out),"bytes":out.stat().st_size}))
