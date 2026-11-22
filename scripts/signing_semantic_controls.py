"""Fresh unchanged physical gates after removing owner-waiver report promotion."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path
from components_runtime import resolve_runtime
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/claims/B12_B13_semantic_20261019/physical_controls_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 BASE.mkdir(exist_ok=False);job=BASE/'job';(job/'scripts').mkdir(parents=True)
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,job/'scripts'/p.name)
 for name in ['examples','motion_player','manifests','persona_robot_bench','supply_rack']:(job/name).symlink_to(ROOT/name,target_is_directory=True)
 hashes={str(p.relative_to(job)):sha(p) for p in (job/'scripts').glob('*.py')}
 (BASE/'protocol.json').write_text(json.dumps(dict(source_files=hashes,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','--binary'])).hexdigest(),semantic_acceptance=False),indent=2)+'\n')
 runtime=resolve_runtime(ROOT)
 for mode in ['control','no_action']:
  command=['flock',str(runtime.lock_path),*runtime.command([str(job/'scripts/components_signing_diagnostic.py'),'--clip','201','--mode',mode,'--assets',str(ROOT/'examples/real_human/signing_humanoid_cohort24/shared/assets'),'--out',str(BASE/mode)])]
  with (BASE/(mode+'.log')).open('x') as f:subprocess.run(command,env=runtime.environment(job),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=450)
 pos=json.loads((BASE/'control/verification.json').read_text());neg=json.loads((BASE/'no_action/verification.json').read_text())
 assert pos['status']==neg['status']=='EXECUTED'
 assert pos['implementation_sha256']==neg['implementation_sha256']==hashes['scripts/components_signing_diagnostic.py']
 assert pos['actuation_control']['measured_delta_rad']>=.1 and pos['actuation_control']['max_joint_error_rad']<=.2 and neg['no_action_max_drift_rad']<=.03
 assert pos['owner_acceptance']==neg['owner_acceptance']=='NOT_ACCEPTED_DIAGNOSTIC_ONLY'
 (BASE/'gate.json').write_text(json.dumps(dict(physics_gate='PASS',semantic_status='NOT_EVALUATED',acceptance='NOT_ACCEPTED',positive=pos['actuation_control'],noop_drift=neg['no_action_max_drift_rad'],implementation_sha256=pos['implementation_sha256'],runtime=runtime.record(),seed='UNSEEDED'),indent=2)+'\n')
if __name__=='__main__':main()
