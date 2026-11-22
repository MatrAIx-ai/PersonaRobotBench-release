"""Bounded real Astra/PhysX hand component smoke runs using the existing broker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from components_runtime import resolve_runtime, source_state
from component_assets import resolve_hand_asset

ROOT=Path(__file__).resolve().parents[1]


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--number',type=int,choices=[649,651,685],required=True);p.add_argument('--persona',choices=['A','B'],required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();runtime=resolve_runtime(ROOT)
    hand_asset=resolve_hand_asset(root=ROOT) if a.number in (649,651) else None
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    environment=runtime.environment(ROOT)
    task=f'v2d_clip{a.number}_thumb_up' if a.number!=685 else 'v2d_clip685_nail_proxy'
    driver='components_hands.py' if a.number!=685 else 'components_hands_nail.py'
    broker_command=[str(runtime.python),str(ROOT/'scripts/astra_broker.py'),'--host','local','--remote-spool',str(a.out/'spool'),'--work',str(a.out/'inference'),'--reasoning-effort','medium','--workers','1','--task-filter',task,'--prompt-policy','v1','--max-requests','8','--drain-file',str(a.out/'broker.drain')]
    driver_command=runtime.command([str(ROOT/'scripts'/driver),'--mode','astra','--persona',a.persona,'--out',str(a.out/'episode'),'--planner-spool',str(a.out/'spool')])
    if a.number!=685:driver_command+=['--number',str(a.number)]
    if hand_asset is not None:driver_command+=['--hand-asset',str(hand_asset)]
    files=[ROOT/'scripts'/n for n in sorted({driver,'components_hands.py','components_hands_run.py','component_assets.py','components_runtime.py','v2d_autonomous_policy.py','v2d_contact_astra_policy.py','astra_broker.py', 'astra_provider.py','interaction_scoring.py'})]
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    git=source_state(ROOT)
    protocol={'clip':a.number,'persona':a.persona,'model':'gpt-6-astra','reasoning_effort':'medium','max_model_calls':8,'max_actions':30,'max_sim_seconds':60,
              'source_commit':git['commit'],'source_hashes':hashes,
              'source_status':git,'runtime':runtime.record(),'broker_command':broker_command,'driver_command':driver_command,
              'scope':'single smoke; no seed sweep; authored scene not source-fidelity evidence'}
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    with runtime.lock():
        with (a.out/'broker.log').open('x') as blog,(a.out/'physics.log').open('x') as plog:
            broker=subprocess.Popen(broker_command,cwd=ROOT,env=environment,stdout=blog,stderr=subprocess.STDOUT,start_new_session=True)
            start=time.monotonic();driver_process=None
            try:
                time.sleep(.5)
                if broker.poll() is not None:raise RuntimeError('Broker did not start')
                driver_process=subprocess.Popen(driver_command,cwd=ROOT,env=environment,stdout=plog,stderr=subprocess.STDOUT,start_new_session=True)
                driver_process.wait(timeout=1200)
            finally:
                if driver_process:stop(driver_process)
                (a.out/'broker.drain').touch()
                try:broker.wait(timeout=60)
                except subprocess.TimeoutExpired:stop(broker)
                (a.out/'execution.json').write_text(json.dumps({'driver_exit':driver_process.returncode if driver_process else None,'broker_exit':broker.returncode,'wall_seconds':time.monotonic()-start,
                    'source_unchanged':all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in hashes.items())},indent=2))


if __name__=='__main__':main()
