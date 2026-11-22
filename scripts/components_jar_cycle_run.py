"""Run one frozen authored jar-cycle episode with the existing Medium broker."""
import argparse,json
from pathlib import Path
from components_runtime import resolve_runtime
from components_jar_cycle_metrics import CLIPS
from prepare_component_astra import prepare_component
from component_execution import run_component


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip',type=int,choices=CLIPS,required=True)
    p.add_argument('--persona',choices=['A','B'],required=True)
    p.add_argument('--max-requests',type=int,choices=range(1,5),default=4)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runtime=resolve_runtime(Path(__file__).resolve().parents[1])
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);job=out/'job'
    manifest=prepare_component(a.clip,job,a.persona,request_budget=a.max_requests);env=runtime.environment(job)
    driver=runtime.command(manifest['simulation_command'][1:])
    broker=[str(runtime.python),*manifest['broker_command'][1:]]
    (out/'protocol.json').write_text(json.dumps(dict(clip=a.clip,persona=a.persona,
        model='gpt-6-astra',reasoning_effort='medium',driver_command=driver,
        broker_command=broker,runtime=runtime.record(),seed='unseeded',max_model_requests=a.max_requests,
        scope=manifest['scope']),indent=2))
    return run_component(runtime,out,job,manifest,driver,broker,env,
        report_name='result.json',expected_status='COMPLETED',timeout=1200)


if __name__=='__main__':raise SystemExit(main())
