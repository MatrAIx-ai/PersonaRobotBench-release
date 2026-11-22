"""Clone only output paths for one explicitly opted-in457 reproduction.

No SDK launch or acceptance. Existing measurements and the original plan stay
untouched; source/native prerequisites must already be installed as documented.
"""
import argparse
import copy
import json
import hashlib
from pathlib import Path


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--new-run',type=Path,required=True)
    a=ap.parse_args();old=json.loads(a.source.read_text())
    if old['schema']!='b07_v2dfix_grab457_plan.v1' or old['id']!=457:raise ValueError('Original457plan required')
    if a.new_run.exists():raise ValueError('Fresh unused run directory required')
    new=copy.deepcopy(old);new['output']=str(a.new_run.resolve()/'actual_wrong_goal_short_relocation')
    new['argv'][new['argv'].index('--output')+1]=new['output']
    if {k for k in old if old[k]!=new[k]}!={'output','argv'}:raise ValueError('Unexpected configuration difference')
    a.new_run.mkdir(parents=True);p=a.new_run/'plan.private.json';p.write_text(json.dumps(new,indent=2)+'\n')
    runtime=Path(new['runtime']);sdk=Path(new['argv'][0]);environment=['ACCEPT_EULA=Y','ISAAC_GPU_INDEX=6',
        'OPENBLAS_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONOPTIMIZE=0',
        'PYTHONPATH='+str(runtime)+':'+str(runtime/'scripts'),
        'LD_LIBRARY_PATH='+str(sdk.parent.parent/'lib'),
        'XDG_CACHE_HOME=/dev/shm/robobench_v2dfix_control_cache',
        'TMPDIR=/dev/shm/robobench_v2dfix_control_tmp']
    receipt=dict(original_plan_sha256=sha(a.source),fresh_plan_sha256=sha(p),changed_fields=['output','argv.--output'],
        bounded_explicit_reproduction_argv=['timeout','--signal=TERM','--kill-after=20s','900s','env',*environment,*new['argv']],
        SDK_started=False,model_calls=0,acceptance_granted=False,
        scope='Same authorized source/runtime/calibration/SDK prerequisites. Invoke the printed argv only to explicitly opt into a new auxiliary execution; fresh measurements need independent scoring/physical/replay review.')
    (a.new_run/'clone_receipt.private.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(plan=str(p),sha256=sha(p),explicit_bounded_argv=receipt['bounded_explicit_reproduction_argv'],SDK_started=False)))


if __name__=='__main__':main()
