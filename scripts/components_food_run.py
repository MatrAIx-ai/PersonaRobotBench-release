"""One isolated real Astra food-task smoke using the team's existing broker."""
import argparse
import json
from pathlib import Path
from prepare_component_astra import prepare_component
from components_runtime import resolve_runtime
from component_execution import run_component, stop


def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=[104, 113, 121, 122, 123, 126, 127, 128, 130, 131, 133, 135, 161, 164, 165, 168, 169, 170, 171, 173, 175, 181, 183],required=True);p.add_argument('--persona',choices=['A','B'],default='A');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--slice-dual-tool',action='store_true',help='Clip 122: use the fixed cutting blade and thin separator variant')
    a=p.parse_args()
    if a.slice_dual_tool and a.clip!=122:p.error('--slice-dual-tool is scoped to clip 122')
    runtime=resolve_runtime(Path(__file__).resolve().parents[1])
    folder=a.out.resolve();folder.mkdir(parents=True,exist_ok=False);job=folder/'job'
    manifest=prepare_component(a.clip,job,a.persona,slice_dual_tool=a.slice_dual_tool)
    environment=runtime.environment(job)
    driver=runtime.command(manifest['simulation_command'][1:])
    broker=[str(runtime.python),*manifest['broker_command'][1:]]
    (folder/'protocol.json').write_text(json.dumps(dict(clip=a.clip,persona=a.persona,model='gpt-6-astra',effort='medium',max_episodes=1,max_decisions=32 if a.clip==127 else 20 if a.clip==122 else 15,max_actions=65,max_sim_seconds=240 if a.clip in (122,127) else 180 if a.clip in (104, 130, 135, 164, 165, 169, 170, 175) else 140,driver_command=driver,broker_command=broker,runtime=runtime.record()),indent=2))
    return run_component(runtime,folder,job,manifest,driver,broker,environment,
        report_name='verification.json',expected_status='EXECUTED')


if __name__=='__main__':raise SystemExit(main())
