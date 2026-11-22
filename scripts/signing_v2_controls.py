"""Frozen scripted physical metrology controls; not evaluated policy rollouts."""
import hashlib,json,subprocess,shutil,time,os
from pathlib import Path
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/claims/signing_semantics_v2_20261019';OUT=BASE/'physical_calibration01'
def save(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def main():
 OUT.mkdir(exist_ok=False);job=OUT/'job';(job/'scripts').mkdir(parents=True)
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,job/'scripts'/p.name)
 source=(job/'scripts/components_signing_diagnostic.py').read_text()
 source=source.replace("p.add_argument('--planner-spool', type=Path)","p.add_argument('--planner-spool', type=Path)\n    p.add_argument('--sequence', type=Path)")
 source=source.replace("if a.mode == 'control':\n            target", "if a.sequence is not None:\n            for step in json.loads(a.sequence.read_text()):\n                action = dict(skill='move_joints' if step['targets'] else 'hold', joint_targets=[dict(joint=k, position_rad=v) for k,v in step['targets'].items()])\n                target = target_vector(action, names, limits, current)\n                speed = np.array([1.8 if any(s in n for s in ['thumb_','index_','middle_','ring_','pinky_']) else .8 for n in names])\n                seconds = max(step['seconds'], float(np.max(abs(target-current)/speed))*1.5)\n                advance(target, seconds, step['name'])\n                events.append(dict(action=action,result=dict(status='success' if np.max(abs(robot.get_joint_positions()[0]-target))<.2 else 'failed'),phase=step['name']))\n        elif a.mode == 'control':\n            target")
 driver=job/'scripts/components_signing_calibration_v2.py';driver.write_text(source)
 sequences={
 'flex':[{ 'name':'neutral_hold','seconds':.5,'targets':{}},{'name':'bilateral_flex','seconds':1,'targets':{f'{s}_{d}_{j}':.7 for s in ['left','right'] for d in ['index','middle','ring','pinky'] for j in ['PIP','DIP']}},{'name':'flex_hold','seconds':.5,'targets':{}},{'name':'release','seconds':1,'targets':{f'{s}_{d}_{j}':0 for s in ['left','right'] for d in ['index','middle','ring','pinky'] for j in ['PIP','DIP']}}],
 'direction': [{'name':'forward_candidate','seconds':1,'targets':{'right_shoulder_pitch_joint':-.5}},{'name':'hold','seconds':.5,'targets':{}},{'name':'reverse','seconds':1,'targets':{'right_shoulder_pitch_joint':0}}],
 'index_shape':[{'name':'index_other_digits_curled','seconds':1,'targets':{f'{s}_{d}_{j}':.7 for s in ['left','right'] for d in ['middle','ring','pinky'] for j in ['PIP','DIP']}},{'name':'hold','seconds':.5,'targets':{}}]}
 for key,seq in sequences.items():save(OUT/(key+'.json'),seq)
 runtime=resolve_runtime(ROOT)
 save(OUT/'protocol.json',dict(scripted_controls=True,semantic_positive_claim=False,seed='UNSEEDED',runtime=runtime.record(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_files={str(p.relative_to(job)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (job/'scripts').glob('*.py')},sequences=sequences))
 for key in ['control','no_action',*sequences]:
  cmd=['flock',str(runtime.lock_path),*runtime.command([str(driver),'--clip','203','--mode',key if key in ['control','no_action'] else 'control','--assets',str(ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'),'--out',str(OUT/key)])]
  if key in sequences:cmd+=['--sequence',str(OUT/(key+'.json'))]
  with (OUT/(key+'.log')).open('x') as log:
   proc=subprocess.Popen(cmd,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   save(OUT/'owned_process.json',dict(pid=proc.pid,command=cmd,current=key))
   start=time.monotonic()
   while proc.poll() is None:
    state=json.loads((BASE/'progress.json').read_text());state.update(batch_status='PHYSICAL_CALIBRATION',current_control=key,controlPID=proc.pid,heartbeatUTC=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat());save(BASE/'progress.json',state)
    if time.monotonic()-start>450:
     import signal;os.killpg(proc.pid,signal.SIGTERM);raise RuntimeError('control timeout; preserved evidence')
    time.sleep(10)
   if proc.returncode:raise RuntimeError(f'control {key} failed: {proc.returncode}')
 save(OUT/'finished.json',dict(status='EXECUTED',semantic_success='NOT_VALIDATED'))
if __name__=='__main__':main()
