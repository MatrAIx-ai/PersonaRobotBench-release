"""Recover/check existing contact measurements without new inference."""
import argparse
import json
from pathlib import Path
import subprocess
from b09_run_owned import ROOT,BASE,atomic
from b09_verify import media
from components_runtime import resolve_runtime
from audit_autonomous_astra import audit
from score_autonomous_astra import score_persona

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--progress-root',type=Path,default=BASE);p.add_argument('--task-group',default='headphone_take_off');a=p.parse_args()
    folder=a.run.resolve();recording=folder/'physics';runtime=resolve_runtime(ROOT)
    output=recording/'original_checker_report.json'
    if not output.exists():
        with (folder/'original_checker.log').open('w') as log:
            result=subprocess.run(runtime.command(['-m','pytest','success_check/rules','--config',recording/'checker_config.json',
                '--measurements',recording/'checker_measurements.json','--mode','strict','--success-report',output,'-q','-p','no:cacheprovider']),
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode in [0,1] and json.loads(output.read_text())['session_complete']
    if not (folder/'replay').exists():
        name=folder.name+'_replay01'
        result=subprocess.run(['python3',str(ROOT/'scripts/b09_run_owned.py'),'--job',str(folder/'job'),'--name',name,'--progress-root',str(a.progress_root),
            'scripts/render_contact_astra.py','--tag','episode','--frames','8','--video-fps','6','--render-dir',str(folder/'replay')],cwd=ROOT)
        assert result.returncode==0
    media(folder/'replay',recording/'trace.json',recording/'verification.json')
    result=audit(folder,ROOT,folder/'replay/video_audit.json');atomic(folder/'final_evidence_audit.json',result)
    report=json.loads((recording/'verification.json').read_text());trace=json.loads((recording/'trace.json').read_text())
    other='B' if report['persona']['id']=='A' else 'A'
    wrong=score_persona(trace,report['autonomous_events'],other,a.task_group,['headphone'])
    atomic(folder/'wrong_persona_control.json',wrong)
    print(json.dumps(dict(status=result['status'],outcomes=result['outcomes'],wrong_persona=wrong['outcome'])))

if __name__=='__main__':main()
