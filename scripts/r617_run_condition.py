"""One locked, frozen authored-617 model condition; never retries inference."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from b09_run_owned import ROOT,atomic,utc
from components_runtime import resolve_runtime
from b09_queue import outage
BASE=ROOT/'outputs/claims/617_repair_20261019'
def main():
    p=argparse.ArgumentParser();p.add_argument('--condition',choices=['stress_B','nominal_A','nominal_B'],required=True);p.add_argument('--attempt',type=int,default=1);a=p.parse_args()
    lock=(BASE/'condition.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((BASE/'control_results.json').read_text())['status']=='PASS_CONTROLS'
    freeze=json.loads((BASE/'checker_freeze.json').read_text())
    for name,digest in freeze['source_files'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    prior=json.loads((ROOT/'outputs/claims/B09_full_20261019/617_B_stress_attempt03/protocol.json').read_text())
    for name,digest in prior['asset_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Fixture changed: '+name
    folder=BASE/f'{a.condition}_attempt{a.attempt:02d}';assert not folder.exists()
    runtime=resolve_runtime(ROOT);state=dict(condition=a.condition,folder=str(folder),supervisor_pid=os.getpid(),phase='LAUNCHING',owned_pids=[])
    def save():
        state['heartbeat_utc']=utc();atomic(BASE/(folder.name+'.supervisor.json'),state)
    command=[sys.executable,str(ROOT/'scripts/b09_contact_run.py'),'--clip','617','--persona',a.condition[-1],
        '--stress','short_motion_once' if a.condition=='stress_B' else 'none','--out',str(folder),'--progress-root',str(BASE),
        '--repair-control',str(BASE/'control_positive03')]
    for phase,cmd in [('RUNNING_EPISODE',command),('FINALIZING_SAVED_MEASUREMENTS',runtime.command([ROOT/'scripts/b09_contact_finalize.py','--run',folder,'--progress-root',BASE]))]:
        if phase.startswith('FINALIZING'):
            blocked=outage(folder)
            if blocked:
                state.update(phase='AUTH_OR_RATE_LIMIT_BLOCKED',reason=blocked);save();return 20
        with (BASE/(folder.name+'.'+phase+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=runtime.environment(ROOT),stdout=log,stderr=subprocess.STDOUT)
            state.update(phase=phase,owned_pids=[child.pid],command=cmd)
            while child.poll() is None:save();time.sleep(5)
        state.update(owned_pids=[],returncode=child.returncode);save()
        if child.returncode!=0:
            state.update(phase='NEEDS_DIAGNOSIS');save();return 1
    result=json.loads((folder/'final_evidence_audit.json').read_text())
    state.update(phase='AUDITED_PENDING_VISUAL_REVIEW',outcomes=result['outcomes']);save()
    progress=json.loads((BASE/'progress.json').read_text());progress.update(heartbeat_utc=utc(),owned_pids=[],phase=state['phase'],current_condition=a.condition,
        semantic=result['outcomes']['original_checker'],physical=result['outcomes']['physical_quality'],recovery=result['outcomes']['recovery'],designed_persona=result['outcomes']['persona'])
    atomic(BASE/'progress.json',progress)
    outcomes=result['outcomes']
    return 0 if all(outcomes[k]=='PASS' for k in ['original_checker','object_state','physical_quality','persona']) and outcomes['recovery']==('PASS' if a.condition=='stress_B' else 'NOT_APPLICABLE') else 3
if __name__=='__main__':sys.exit(main())
