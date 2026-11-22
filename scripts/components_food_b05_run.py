"""One isolated real Astra food-task smoke using the team's existing broker."""
import argparse
import json
from pathlib import Path
from prepare_component_astra import prepare_component
from components_runtime import resolve_runtime
from components_b05_registry import FOOD_CLIPS, FOOD_GROUPS
from components_food_b05 import episode_seconds
from component_execution import run_component, stop


def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=sorted(FOOD_CLIPS),required=True);p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    runtime=resolve_runtime(Path(__file__).resolve().parents[1])
    folder=a.out.resolve();folder.mkdir(parents=True,exist_ok=False);job=folder/'job'
    manifest=prepare_component(a.clip,job,a.persona,implementation='b05')
    environment=runtime.environment(job)
    driver=runtime.command(manifest['simulation_command'][1:])
    broker=[str(runtime.python),*manifest['broker_command'][1:]]
    (folder/'protocol.json').write_text(json.dumps(dict(clip=a.clip,persona=a.persona,model='gpt-6-astra',effort='medium',max_episodes=1,max_decisions=FOOD_GROUPS[FOOD_CLIPS[a.clip][0]]['max_decisions'],max_actions=65,max_sim_seconds=episode_seconds(a.clip),component_implementation='b05_components_v1',driver_command=driver,broker_command=broker,runtime=runtime.record()),indent=2))
    return run_component(runtime,folder,job,manifest,driver,broker,environment,
        report_name='verification.json',expected_status='EXECUTED')


if __name__=='__main__':raise SystemExit(main())
