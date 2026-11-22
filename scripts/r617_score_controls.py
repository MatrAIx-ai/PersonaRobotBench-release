"""Score measured 617 physical controls; these are not model rollouts."""
import json,subprocess,hashlib
import numpy as np
from pathlib import Path
from b09_run_owned import ROOT,atomic,utc
from components_runtime import resolve_runtime
BASE=ROOT/'outputs/claims/617_repair_20261019'
def main():
    runtime=resolve_runtime(ROOT);results=[]
    freeze=json.loads((BASE/'checker_freeze.json').read_text())
    for job in sorted(BASE.glob('control_*')):
        recording=job/'outputs/contact_transfer/positive'
        if not (recording/'verification.json').exists():continue
        for script,result in [('score_contact_astra.py','checker_results.json'),('score_autonomous_astra.py','autonomy_persona_results.json')]:
            if not (recording/result).exists():
                with (job/(script+'.log')).open('x') as log:
                    subprocess.run(runtime.command([job/'scripts'/script,'--recording',recording]),cwd=job,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,check=True)
        output=recording/'original_checker_report.json'
        if not output.exists():
            with (job/'original_checker.log').open('x') as log:
                result=subprocess.run(runtime.command(['-m','pytest','success_check/rules','--config',recording/'checker_config.json','--measurements',recording/'checker_measurements.json','--mode','strict','--success-report',output,'-q','-p','no:cacheprovider']),cwd=ROOT,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT)
                assert result.returncode in (0,1)
        original=json.loads(output.read_text());assert original['criteria_sha256']==freeze['criteria_sha256']
        task=json.loads((recording/'checker_results.json').read_text());quality=json.loads((recording/'autonomy_persona_results.json').read_text())
        report=json.loads((recording/'verification.json').read_text());events=report.get('autonomous_events',[])
        interrupted=[e for e in events if e['result'].get('fault_injection')]
        reacquired=bool(interrupted) and all(any(e['index']>failed['index'] and e['action']['skill']==failed['action']['skill'] and e['result']['status']=='success' for e in events) for failed in interrupted)
        row=dict(condition=job.name,original=task['original_uploaded_checker']['outcome'],object_state=task['release_object_state_checker']['outcome'],physics=quality['physical_quality']['outcome'],recovery=quality['recovery']['outcome'],physical_reacquisition_observed=reacquired,recovery_scope='Original recovery score retained. It requires a different real model request; authored controls have no model requests, so physical reacquisition is reported separately.',persona=quality['persona']['outcome'],model_calls=0,trace_sha256=hashlib.sha256((recording/'trace.json').read_bytes()).hexdigest(),physical_metrics=quality['physical_quality'].get('measurements',{}))
        results.append(row)
        if 'wrong' in job.name:
            trace=json.loads((recording/'trace.json').read_text());i=report['joint_names'].index('right_shoulder_pitch_joint')
            row['measured_wrong_arm_range_rad']=float(np.ptp([f['joint_positions_rad'][i] for f in trace]))
            row['valid_wrong_action_control']=row['measured_wrong_arm_range_rad']>.25
    current={r['condition']:r for r in results};required=['control_positive03','control_noop03','control_wrong04']
    qualified=all(n in current for n in required)
    if qualified:
        pos=current[required[0]];qualified=all(pos[k]=='PASS' for k in ['original','object_state','physics','persona']) and pos['physical_reacquisition_observed'] and all(current[n][k]=='FAIL' for n in required[1:] for k in ['original','object_state']) and current['control_wrong04']['valid_wrong_action_control']
    value=dict(utc=utc(),status='PASS_CONTROLS' if qualified else 'NOT_QUALIFIED',controls=results,scope='Authored physical controls; zero Astra calls',source_persona='NOT_VALIDATED')
    atomic(BASE/'control_results.json',value);print(json.dumps(value))
if __name__=='__main__':main()
