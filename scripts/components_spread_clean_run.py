"""Run one frozen, bounded Astra material trial using the existing team broker."""
import argparse,json
from pathlib import Path
from prepare_component_astra import prepare_component
from components_material_registry import MATERIAL_GROUPS
from components_spread_profile import PROFILES
from components_runtime import resolve_runtime
from component_execution import run_component, stop


def main():
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,choices=sorted(MATERIAL_GROUPS),required=True)
    p.add_argument('--persona',choices=['A','B'],required=True);p.add_argument('--embodiment',choices=['g1','fixture'],required=True)
    p.add_argument('--spread-profile',choices=PROFILES)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runtime=resolve_runtime(Path(__file__).resolve().parents[1])
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);job=out/'job'
    manifest=prepare_component(a.clip,job,a.persona,embodiment=a.embodiment,spread_profile=a.spread_profile)
    env=runtime.environment(job)
    driver=runtime.command(manifest['simulation_command'][1:])
    broker=[str(runtime.python),*manifest['broker_command'][1:]]
    (out/'protocol.json').write_text(json.dumps(dict(clip=a.clip,persona=a.persona,embodiment=a.embodiment,
        model='gpt-6-astra',reasoning_effort='medium',driver_command=driver,broker_command=broker,
        trial_count=1,runtime=runtime.record(),scope='Authored mounted-tool material task; no source-fidelity claim'),indent=2))
    return run_component(runtime,out,job,manifest,driver,broker,env,
        report_name='result.json',expected_status='COMPLETED')


if __name__=='__main__':raise SystemExit(main())
