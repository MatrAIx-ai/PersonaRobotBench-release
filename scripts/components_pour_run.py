"""Run one frozen, bounded Astra pour trial (clips 120/159) using the existing team broker."""
import argparse,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from prepare_component_astra import prepare_component
from components_runtime import resolve_runtime
from components_pour import CLIPS,DEFAULT_MAX_DECISIONS,MAX_ACTIONS,EPISODE_S


def stop(process,grace=20):
    if process is not None and process.poll() is None:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=grace)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',type=int,choices=sorted(CLIPS),required=True)
    p.add_argument('--persona',choices=['A','B'],required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--driver-timeout-s',type=float,default=5400.,help='wall-clock cap on the physics driver: Isaac start-up, 120 s of physics at 5-8x real time and 15 model decisions of 30-120 s each fit inside a 2 h job; on expiry SIGTERM makes the driver score and write its terminal state');a=p.parse_args()
    runtime=resolve_runtime(Path(__file__).resolve().parents[1])
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);job=out/'job'
    manifest=prepare_component(a.clip,job,a.persona)
    env=runtime.environment(job)
    driver=runtime.command(manifest['simulation_command'][1:])
    broker=[str(runtime.python),*manifest['broker_command'][1:]]
    (out/'protocol.json').write_text(json.dumps(dict(clip=a.clip,persona=a.persona,model='gpt-6-astra',reasoning_effort='medium',driver_command=driver,broker_command=broker,
        trial_count=1,max_decisions=DEFAULT_MAX_DECISIONS,max_actions=MAX_ACTIONS,max_sim_seconds=EPISODE_S,driver_timeout_s=a.driver_timeout_s,runtime=runtime.record(),
        scope='Authored joint-driven pour stage holding the source-locked jug fixture; mounted, no grasp; no source-fidelity claim'),indent=2))
    with runtime.lock():
        with (out/'broker.log').open('x') as blog,(out/'physics.log').open('x') as plog:
            start=time.monotonic();b=subprocess.Popen(broker,cwd=job,env=env,stdout=blog,stderr=subprocess.STDOUT,start_new_session=True);d=None
            try:
                time.sleep(.5)
                if b.poll() is not None:raise RuntimeError('Broker startup failed')
                d=subprocess.Popen(driver,cwd=job,env=env,stdout=plog,stderr=subprocess.STDOUT,start_new_session=True)
                d.wait(timeout=a.driver_timeout_s)
            finally:
                stop(d,grace=120);(job/'broker.drain').touch()  # the driver's SIGTERM handler scores and writes result.json and the traces first
                try:b.wait(timeout=90)
                except subprocess.TimeoutExpired:stop(b)
                intact=all(hashlib.sha256((job/k).read_bytes()).hexdigest()==v for k,v in manifest['source_files'].items())
                (out/'execution.json').write_text(json.dumps(dict(driver_exit=d.returncode if d else None,broker_exit=b.returncode,
                    wall_seconds=time.monotonic()-start,frozen_source_hashes_intact=intact),indent=2))


if __name__=='__main__':main()
