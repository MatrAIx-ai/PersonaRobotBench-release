"""Decode measured-state video and verify every native presentation timestamp."""
from pathlib import Path
import argparse, hashlib, json, re, subprocess
import numpy as np
import imageio_ffmpeg

p=argparse.ArgumentParser();p.add_argument('--render',type=Path,required=True)
p.add_argument('--measurement',type=Path,required=True);a=p.parse_args()
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
proof_path=a.render/'media_verification.json';assert not proof_path.exists()
provenance=json.loads((a.render/'render_provenance.json').read_text())
measurement=json.loads(a.measurement.read_text());assert provenance['id']==measurement['id']
assert sha(a.measurement)==provenance['measured_report_sha256']
assert sha(a.render/'renderer_snapshot.py')==provenance['renderer_sha256']
trace=a.measurement.parent/'private_measured_trace.npz'
assert sha(trace)==provenance['trace_sha256']==measurement['measured_trace_sha256']
with np.load(trace,allow_pickle=False) as z:times=np.r_[0.,z['finger_readback_times_seconds']]
expected=times[provenance['sampled_native_frame_indices']]
video=a.render/'measured_review.mp4'
command=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','info','-copyts','-i',str(video),
    '-vf','showinfo','-vsync','0','-enc_time_base','1:1000000','-f','null','-']
decoded=subprocess.run(command,capture_output=True,text=True);assert decoded.returncode==0
clock=re.search(r'config in time_base:\s*(\d+)/(\d+)',decoded.stderr);assert clock
scale=int(clock[1])/int(clock[2])
actual=np.array([int(x) for x in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',decoded.stderr)])*scale
assert len(actual)==len(expected) and np.all(np.diff(actual)>0)
error=float(np.max(abs(actual-expected)));assert error<2e-6
result=dict(status='PASS_COMPLETE_DECODE_AND_NATIVE_PTS_AUDIT',id=provenance['id'],
    frames=len(actual),maximum_native_pts_error_s=error,bytes=video.stat().st_size,sha256=sha(video),
    measured_report_sha256=sha(a.measurement),render_provenance_sha256=sha(a.render/'render_provenance.json'),
    verifier_sha256=sha(Path(__file__)),source_or_physics_rerun=False,
    interpretation='Video integrity and native-clock visualization only; not task/persona success')
with proof_path.open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
