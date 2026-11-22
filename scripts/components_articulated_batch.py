"""Sequential B01 evaluation, gated by matching physical controls for each family."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from b01_task_catalog import ARTICULATED_IDS, task_group
from components_articulated import make_spec
from components_board_run import run_episode

REPRESENTATIVES = [505, 501, 503, 518, 512]


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def checker_signature(config):
    config=copy.deepcopy(config);config.pop('sample',None)
    return config


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['controls','astra'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--controls',type=Path)
    p.add_argument('--clips',type=int,nargs='+',choices=ARTICULATED_IDS,default=ARTICULATED_IDS)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    if a.phase=='controls':
        jobs=[(n,mode) for n in REPRESENTATIVES for mode in ['reference','no-action','wrong-action']]
    else:
        if a.controls is None:raise ValueError('--controls is required for Astra evaluation')
        controls=read(a.controls);grouped={}
        for r in controls['rows']:grouped.setdefault(r['task_group'],{})[r['mode']]=r
        for n in a.clips:
            spec=make_spec(n);group=grouped.get(spec['task_group'],{})
            if set(group)!={'reference','no-action','wrong-action'}:raise ValueError('Missing control family')
            scene_hashes=set()
            for mode,r in group.items():
                path=Path(r['episode']);report=path/'job/evidence/verification.json'
                if sha(report)!=r['report_sha256'] or r['task']!=('PASS' if mode=='reference' else 'FAIL'):
                    raise ValueError('Control outcome/hash mismatch')
                if checker_signature(read(path/'job/task_config.json'))!=checker_signature(spec['config']):
                    raise ValueError('Checker differs from validated family')
                scene_hashes.add(sha(path/'job/evidence/initial.usda'))
                if sha(path/'job/scripts/components_articulated.py') != sha(Path(__file__).with_name('components_articulated.py')):
                    raise ValueError('Physics implementation changed after controls')
            if len(scene_hashes)!=1:raise ValueError('Controls use different initial scenes')
        jobs=[(n,'astra') for n in a.clips]
    for n,mode in jobs:
        episode=a.out/f'{n}_{mode}_attempt01'
        error=None
        try:
            run_episode(SimpleNamespace(clip=n,mode=mode,out=episode,render=mode in ('reference','astra')))
        except Exception as exc:
            error=repr(exc)
        path=episode/'job/evidence/verification.json'
        report=read(path) if path.exists() else {}
        row=dict(clip=n,task_group=task_group(n),mode=mode,episode=str(episode),error=error,
                 task=report.get('task_checker',{}).get('outcome','NOT_EVALUABLE'),persona='N/A',
                 sample_acceptance='IN_PROGRESS',report_sha256=sha(path) if path.exists() else None)
        rows.append(row);(a.out/'results.json').write_text(json.dumps(dict(phase=a.phase,rows=rows),indent=2)+'\n')
        print('B01_BATCH_EPISODE',json.dumps(row),flush=True)
        if a.phase=='controls' and (error or row['task']!=('PASS' if mode=='reference' else 'FAIL')):
            raise RuntimeError('Physical control failed; stop before model evaluation and diagnose')


if __name__=='__main__':main()
