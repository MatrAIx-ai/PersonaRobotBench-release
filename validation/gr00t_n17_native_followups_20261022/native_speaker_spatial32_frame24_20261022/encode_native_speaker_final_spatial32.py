from pathlib import Path
import numpy as np,json,hashlib,bisect
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
r=Path("/run/user/1761608726/personarobotbench_gr00t_20261019");o=r/"native_speaker_spatial32_frame24_20261022";dirs=[o/"episodes/task087_A_spatial_tool24_budget8_seed115_steps32",o/"episodes/task087_B_spatial_tool24_budget8_seed115_steps32"];data=[];scores=[];traces=[]
assert json.loads((o/"A_spatial_independent_audit.json").read_text())["passed"]
for d in dirs:
 with np.load(d/"overview_frames.npz") as z:
  frames,times=z["frames"].copy(),z["time_s"].copy();assert len(frames)==len(times) and np.all(np.diff(times)>0) and times[0]==0 and times[-1]<=15+1e-6;data.append((frames,times))
 scores.append(json.loads((d/"native_score.json").read_text()));traces.append([json.loads(x) for x in (d/"native_trace.jsonl").read_text().splitlines()])
assert scores[0]["success"] and not scores[1]["success"] and all(scores[0]["checks"].values())
out=r/"video_review/native_task087_final_spatial32_A_PASS_B_FAIL.mp4";font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",21);w=imageio_ffmpeg.write_frames(str(out),(1280,640),fps=30,codec="libx264",pix_fmt_in="rgb24",pix_fmt_out="yuv420p",quality=8,macro_block_size=2,output_params=["-movflags","+faststart"]);w.send(None)
for tick in range(451):
 t=tick/30;im=Image.new("RGB",(1280,640),(18,22,28));dr=ImageDraw.Draw(im);dr.text((12,8),"Original Native Task87 | fixed GR00T N1.7 /32 steps | A target30%: PASS | B target70%: FAIL",font=font,fill=(170,245,180));dr.text((12,40),f"Simulation t={t:.3f}s. A: blue release0.283s,30% PASS. B: two presses,50% FAIL. Shared32-step sampler,budget8.",font=font,fill="white")
 for col,(frames,times) in enumerate(data):
  i=max(0,bisect.bisect_right(times,t)-1);capture=float(times[i]);trace_index=min(len(traces[col])-1,round(capture*120));volume=traces[col][trace_index]["volume_percent_from_physical_switch"];label="A ORIGINAL NATIVE PASS" if col==0 else "B FAIL";color=(160,245,170) if col==0 else (255,175,155);dr.text((col*640+10,76),f"{label}; capture {capture:.3f}s; volume {volume}%",font=font,fill=color);im.paste(Image.fromarray(frames[i]),(col*640,100))
 dr.text((12,600),"Actual15s physics; original RGB held at capture times. No motion replay/retiming. Persona not yet validated.",font=font,fill="white");w.send(np.asarray(im))
w.close();receipt={"scope":"Independently audited original native task87A toolY-24 PASS and matched B two-press FAIL. Shared declared budget8 holds the last applied model command after complete chunks; original15s physics continues. Fixed weights, no synthetic task or trajectory edit or score relaxation. Persona fidelity not established.","source_episodes":[str(d) for d in dirs],"source_sha256":{str(d/name):hashlib.sha256((d/name).read_bytes()).hexdigest() for d in dirs for name in ["overview_frames.npz","native_trace.jsonl","native_score.json","policy/inferences/model_receipt.json"]},"audit_sha256":hashlib.sha256((o/"A_spatial_independent_audit.json").read_bytes()).hexdigest(),"video_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"compute_host":"CS01","presentation":"Original overviewRGB0..15s,451frames30fps, original capture times and native volume printed. No motion interpolation, retiming, replay or new physics. Full15s records preserved."};out.with_suffix(".provenance.json").write_text(json.dumps(receipt,indent=2));print(str(out))
