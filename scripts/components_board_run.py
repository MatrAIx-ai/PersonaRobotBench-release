"""Freeze and run one clip 140 control or Astra Medium episode with the shared lock."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from components_food_run import stop
from components_runtime import resolve_runtime, source_state
from prepare_component_astra import prepare_component, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip', type=int, choices=[140], default=140)
    parser.add_argument('--mode', choices=['astra', 'reference', 'no-action'], default='astra')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--render', action='store_true', help='Render recorded measurements after execution')
    args = parser.parse_args()
    run_episode(args)


def run_episode(args):
    """Shared frozen-job orchestration; each caller restricts its supported IDs."""
    from b01_task_catalog import ARTICULATED_IDS, CONTACT_IDS
    articulated = args.clip in ARTICULATED_IDS
    remaining = args.clip in CONTACT_IDS
    root = Path(__file__).resolve().parents[1]
    runtime = resolve_runtime(root)
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    job = out/'job'
    manifest = prepare_component(args.clip, job, root=root)
    command = manifest['simulation_command']
    command[command.index('--mode')+1] = args.mode
    manifest['mode'] = args.mode
    (job/'prepared.json').write_text(json.dumps(manifest, indent=2)+'\n')
    environment = runtime.environment(job)
    driver = runtime.command(command[1:])
    broker = [str(runtime.python), *manifest['broker_command'][1:]] if args.mode == 'astra' else None
    protocol = dict(clip_id=args.clip, mode=args.mode, persona=None, persona_evaluation='N/A',
                    model='gpt-6-astra' if broker else None, reasoning_effort='medium' if broker else None,
                    max_episodes=1, max_actions=30 if articulated else 40, max_decisions=12 if articulated else 15,
                    max_control_sim_seconds=100 if articulated else 160,
                    driver_command=driver, broker_command=broker, runtime=runtime.record(),
                    source_state=source_state(root), source_sample=manifest['source_sample'])
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    b = d = None
    with runtime.lock():
        start = time.monotonic()
        with (out/'physics.log').open('x') as pl, (out/'broker.log').open('x') as bl:
            try:
                if broker:
                    b = subprocess.Popen(broker, cwd=job, env=environment, stdout=bl, stderr=subprocess.STDOUT, start_new_session=True)
                    time.sleep(.5)
                    if b.poll() is not None:raise RuntimeError('Broker startup failed')
                d = subprocess.Popen(driver, cwd=job, env=environment, stdout=pl, stderr=subprocess.STDOUT, start_new_session=True)
                d.wait(timeout=1800)
            finally:
                stop(d)
                if b is not None:
                    (job/'broker.drain').touch()
                    try:b.wait(timeout=90)
                    except subprocess.TimeoutExpired:stop(b)
                intact = all(sha(job/name) == value for name,value in manifest['source_files'].items())
                execution = dict(driver_exit=d.returncode if d else None, broker_exit=b.returncode if b else None,
                                 wall_seconds=time.monotonic()-start, frozen_source_hashes_intact=intact)
                (out/'execution.json').write_text(json.dumps(execution, indent=2)+'\n')
    if not intact or d is None or d.returncode != 0 or (b is not None and b.returncode != 0):
        raise RuntimeError('Episode execution failed; inspect physics.log, broker.log and execution.json')
    if args.mode == 'astra':
        from audit_component_inference import audit
        result = audit(job/'evidence/verification.json', job/'evidence/execution_events.json', job/'spool', job/'inference')
        (out/'inference_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    report = json.loads((job/'evidence/verification.json').read_text())
    if args.render:
        renderer='components_remaining_render.py' if remaining else 'components_articulated_render.py' if articulated else 'components_food_render.py'
        command = runtime.command(['scripts/'+renderer, '--run', str(job/'evidence'), '--out', str(out/'replay01')])
        with runtime.lock(), (out/'render.log').open('x') as log:
            rendered = subprocess.run(command, cwd=job, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        (out/'render_execution.json').write_text(json.dumps(dict(command=command, exit_code=rendered.returncode), indent=2)+'\n')
        rendered.check_returncode()
    print(json.dumps(dict(output=str(out),task=report.get('task_checker'),persona=report.get('persona_checker'),
                          physics=report.get('physics_validation')), indent=2))


if __name__ == '__main__':main()
