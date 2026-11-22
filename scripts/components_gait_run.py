"""Bounded real Astra/PhysX G1 stepping-in-place (原地踏步) runs for B10 Gait3D IDs using the existing broker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from components_runtime import resolve_runtime, source_state

ROOT=Path(__file__).resolve().parents[1]


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--number',type=int,choices=range(49,99),metavar='{49..98}',required=True)
    p.add_argument('--persona',choices=['A','B','S'],required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gait3d-root',type=Path,help='Licensed source root (default PRB_GAIT3D_ROOT or checkout); frozen history features are used for persona S')
    a=p.parse_args();runtime=resolve_runtime(ROOT)
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    environment=runtime.environment(ROOT)
    task=f'v2d_clip{a.number}_step_in_place'
    # The broker needs no Isaac; a containerized Isaac Python may not see the host codex CLI.
    broker_python=os.environ.get('PRB_BROKER_PYTHON',str(runtime.python))
    broker_command=[broker_python,str(ROOT/'scripts/astra_broker.py'),'--host','local','--remote-spool',str(a.out/'spool'),'--work',str(a.out/'inference'),'--reasoning-effort','medium','--workers','1','--task-filter',task,'--prompt-policy','v1','--max-requests','8','--drain-file',str(a.out/'broker.drain')]
    driver_command=runtime.command([str(ROOT/'scripts/components_gait.py'),'--mode','astra','--number',str(a.number),'--persona',a.persona,'--out',str(a.out/'episode'),'--planner-spool',str(a.out/'spool')])
    if a.gait3d_root:driver_command+=['--gait3d-root',str(a.gait3d_root.resolve())]
    files=[ROOT/'scripts'/n for n in ('components_gait.py','components_gait_run.py','gait3d_support.py','gait3d_source_persona.py','gait3d_g1_retarget.py','components_runtime.py','v2d_autonomous_policy.py','v2d_contact_astra_policy.py','astra_broker.py','astra_provider.py','interaction_scoring.py')]
    files+=[ROOT/'success_check'/n for n in ('preprocessing/shared/gait.py','preprocessing/gait_stepping.py','rules/test_gait_stepping.py','configs/task_group_configs/gait3d/step_in_place.json')]
    files+=[ROOT/'reports'/n for n in ('gait3d_source_persona_rule.json','gait3d_b10_source_persona_calibration.json')]
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    git=source_state(ROOT)
    protocol={'clip':a.number,'persona':a.persona,'model':'gpt-6-astra','reasoning_effort':'medium','max_model_calls':8,'max_actions':30,'max_sim_seconds':60,
              'source_commit':git['commit'],'source_hashes':hashes,
              'source_status':git,'runtime':runtime.record(),'broker_python':broker_python,'broker_command':broker_command,'driver_command':driver_command,
              'seed':'unseeded; deterministic CPU PhysX given identical actions',
              'subtask':'stepping_in_place','scope':'single run; no seed sweep; stepping in place on a fixed-pelvis harness, not free walking; authored scene is not source-scene evidence'}
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    with runtime.lock():
        with (a.out/'broker.log').open('x') as blog,(a.out/'physics.log').open('x') as plog:
            broker=subprocess.Popen(broker_command,cwd=ROOT,env=environment,stdout=blog,stderr=subprocess.STDOUT,start_new_session=True)
            start=time.monotonic();driver_process=None
            try:
                time.sleep(.5)
                if broker.poll() is not None:raise RuntimeError('Broker did not start')
                driver_process=subprocess.Popen(driver_command,cwd=ROOT,env=environment,stdout=plog,stderr=subprocess.STDOUT,start_new_session=True)
                driver_process.wait(timeout=2400)
            finally:
                if driver_process:stop(driver_process)
                (a.out/'broker.drain').touch()
                try:broker.wait(timeout=60)
                except subprocess.TimeoutExpired:stop(broker)
                (a.out/'execution.json').write_text(json.dumps({'driver_exit':driver_process.returncode if driver_process else None,'broker_exit':broker.returncode,'wall_seconds':time.monotonic()-start,
                    'source_unchanged':all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in hashes.items())},indent=2))


if __name__=='__main__':main()
