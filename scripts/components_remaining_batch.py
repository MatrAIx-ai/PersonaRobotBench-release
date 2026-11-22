"""Sequential physical controls followed by independent B01 Astra episodes."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from b01_task_catalog import CONTACT_IDS,task_group
from components_board_run import run_episode


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clips',type=int,nargs='+',choices=CONTACT_IDS,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    representatives={}
    for n in a.clips:representatives.setdefault(task_group(n),n)
    controls=[];episodes=[];scene_hashes={}
    for group,n in representatives.items():
        for mode in ['reference','no-action','wrong-action']:
            output=a.out/f'{n}_{mode}_attempt01'
            run_episode(SimpleNamespace(clip=n,mode=mode,out=output,render=mode=='reference'))
            report=read(output/'job/evidence/verification.json')
            result=report['task_checker']['outcome']
            row=dict(clip=n,task_group=group,mode=mode,episode=str(output),task=result,
                     report_sha256=sha(output/'job/evidence/verification.json'))
            controls.append(row);(a.out/'controls.json').write_text(json.dumps({'rows':controls},indent=2)+'\n')
            if result!=('PASS' if mode=='reference' else 'FAIL'):raise RuntimeError('Unexpected physical control outcome')
            initial=sha(output/'job/evidence/initial.usda')
            if group in scene_hashes and scene_hashes[group]!=initial:raise RuntimeError('Initial scenes differ between controls')
            scene_hashes[group]=initial
    for n in a.clips:
        output=a.out/f'{n}_astra_attempt01';error=None
        try:
            run_episode(SimpleNamespace(clip=n,mode='astra',out=output,render=True))
            if sha(output/'job/evidence/initial.usda') != scene_hashes[task_group(n)]:
                raise ValueError('Model/control initial scene mismatch')
        except Exception as exc:error=repr(exc)
        report_path=output/'job/evidence/verification.json'
        report=read(report_path) if report_path.exists() else {}
        row=dict(clip=n,task_group=task_group(n),mode='astra',episode=str(output),error=error,
                 task=report.get('task_checker',{}).get('outcome','NOT_EVALUABLE'),
                 criteria_origin=report.get('criteria_origin'),report_sha256=sha(report_path) if report_path.exists() else None)
        episodes.append(row);(a.out/'results.json').write_text(json.dumps({'phase':'astra','rows':episodes},indent=2)+'\n')
        print('B01_REMAINING_EPISODE',json.dumps(row),flush=True)


if __name__=='__main__':main()
