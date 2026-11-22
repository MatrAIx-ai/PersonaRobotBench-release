"""Composite component controls, not linguistic positives or model rollouts."""
import json,subprocess,hashlib,time
from pathlib import Path
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/signing_semantics_v2_20261019';OLD=BASE/'physical_calibration01';OUT=BASE/'component_controls02'
def main():
 OUT.mkdir(exist_ok=False);runtime=resolve_runtime(ROOT);driver=OLD/'job/scripts/components_signing_calibration_v2.py'
 shape={f'{s}_{d}_{j}':.7 for s in ['left','right'] for d in ['middle','ring','pinky'] for j in ['PIP','DIP']}
 sequences={}
 for name,hand,direction in [('go_component_positive',shape,-.5),('go_wrong_shape',{},-.5),('go_opposite_direction',shape,.5)]:
  sequences[name]=[dict(name='prepare',seconds=1,targets=hand),dict(name='stroke',seconds=1,targets={f'{s}_shoulder_pitch_joint':direction for s in ['left','right']}),dict(name='hold',seconds=.5,targets={})]
 sequences['tid_lateral_flat']=[dict(name='prepare',seconds=2,targets={'right_wrist_pitch_joint':-1.2}),dict(name='lateral_out',seconds=1,targets={'right_shoulder_roll_joint':-.3}),dict(name='lateral_back',seconds=1,targets={'right_shoulder_roll_joint':0}),dict(name='hold',seconds=.5,targets={})]
 (OUT/'protocol.json').write_text(json.dumps(dict(sequences=sequences,driver_sha256=hashlib.sha256(driver.read_bytes()).hexdigest(),checker_sha256=hashlib.sha256((ROOT/'scripts/signing_measured_v2.py').read_bytes()).hexdigest(),criteria_sha256=hashlib.sha256((ROOT/'configs/signing_semantics/contracts_v2_components.json').read_bytes()).hexdigest(),controls_only=True,no_linguistic_positive_claim=True,seed='UNSEEDED',runtime=runtime.record()),indent=2))
 for name,seq in sequences.items():
  path=OUT/(name+'.json');path.write_text(json.dumps(seq));cmd=['flock',str(runtime.lock_path),*runtime.command([str(driver),'--clip','225' if name.startswith('tid') else '303','--mode','control','--sequence',str(path),'--assets',str(ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'),'--out',str(OUT/name)])]
  with (OUT/(name+'.log')).open('x') as log:
   p=subprocess.Popen(cmd,env=runtime.environment(OLD/'job'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);(OUT/'owned_process.json').write_text(json.dumps(dict(pid=p.pid,name=name,command=cmd)))
   start=time.monotonic()
   while p.poll() is None:
    (OUT/'heartbeat.json').write_text(json.dumps(dict(timeUTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),pid=p.pid,current=name)))
    if time.monotonic()-start>900:
     import os,signal;os.killpg(p.pid,signal.SIGTERM);raise RuntimeError('bounded control timeout')
    time.sleep(10)
   if p.returncode:raise RuntimeError(f'{name} failed {p.returncode}')
 (OUT/'finished.json').write_text(json.dumps(dict(status='EXECUTED')))
if __name__=='__main__':main()
