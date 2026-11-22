"""One bounded tap episode through the existing Astra Medium broker and runtime."""
import argparse
import json
from pathlib import Path
from components_runtime import resolve_runtime
from components_tap_metrics import CLIPS
from prepare_component_astra import prepare_component
from component_execution import run_component


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',type=int,choices=CLIPS,required=True)
    p.add_argument('--persona',choices=['A','B'],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runtime=resolve_runtime(Path(__file__).resolve().parents[1]);out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);job=out/'job'
    manifest=prepare_component(a.clip,job,a.persona);env=runtime.environment(job)
    driver=runtime.command(manifest['simulation_command'][1:]);broker=[str(runtime.python),*manifest['broker_command'][1:]]
    (out/'protocol.json').write_text(json.dumps(dict(clip=a.clip,persona=a.persona,model='gpt-6-astra',reasoning_effort='medium',
        driver_command=driver,broker_command=broker,runtime=runtime.record(),trial_count=1,max_model_requests=4),indent=2))
    return run_component(runtime,out,job,manifest,driver,broker,env,
        report_name='result.json',expected_status='COMPLETED',timeout=1200)


if __name__=='__main__':raise SystemExit(main())
