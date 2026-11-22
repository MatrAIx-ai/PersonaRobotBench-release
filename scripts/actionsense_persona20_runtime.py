"""Explicit CLI compatibility for earlier qualified native producer commits.

Some native batch parsers predate optional archive-size CLI arguments. Omit
only those unsupported transport flags; leave native task/model/controller
configuration intact. The current pilot collector separately retains traces.
The failed preparation logs and original frozen scorer stay unchanged.
"""
from pathlib import Path
import subprocess
import actionsense_persona20 as pilot

ORIGINAL_COMMAND=pilot.command


def command(plan,prepare=False):
    cmd=ORIGINAL_COMMAND(plan,prepare)
    parser=(Path(plan['producer'])/'scripts/persona_run/batch.py').read_text()
    for flag in ('--archive-max-file-mib','--archive-max-decoded-mib'):
        if flag not in parser and flag in cmd:
            i=cmd.index(flag);del cmd[i:i+2]
    return cmd


def preflight(path):
    path=Path(path);plan=pilot.read(path);pilot.verify(plan);out=path.parent
    if (out/'preflight.json').exists():return dict(clip_id=plan['clip_id'],status='PRESERVED_PREPARED')
    cmd=command(plan,True)
    pilot.require(not Path(plan['prepared_run']).parent.exists(),'Existing native preparation requires inspection; no overwrite')
    receipt=dict(plan=pilot.artifact(path),launcher=pilot.artifact(__file__),
      original_command=ORIGINAL_COMMAND(plan,True),compatible_command=cmd,
      reason='Older qualified native parser may lack optional archive-size flags; no native task, criterion or model change.',
      old_archive_scope='Historical producer default archive limit retained; explicit pilot payload collector must archive measured trace separately.')
    pilot.write(out/'runtime_compatibility.json',receipt)
    with (out/'prepare_compat.log').open('x') as stream:
        proc=subprocess.run(cmd,cwd=plan['producer'],env=pilot.environment(),stdout=stream,stderr=subprocess.STDOUT,timeout=600)
    pilot.require(proc.returncode==0,'Compatible preparation failed; see prepare_compat.log')
    trial=Path(plan['prepared_run']);report=pilot.read(trial/'run.json')
    pilot.require(report['status']=='PREPARED','Native preparation blocked')
    old=pilot.read(Path(plan['old_run']).parent/'job/prepared.json');new=pilot.read(trial/'job/prepared.json')
    for k in ('clip_id','source_sample','persona','component_implementation','embodiment','simulation_command','native_food_qualification'):
        pilot.require(old[k]==new[k],'Qualified native field changed: '+k)
    checked={}
    for rel,h in old['source_files'].items():
        if rel=='profile_policy_input.json' or rel.startswith('profile_binding/'):continue
        pilot.require(new['source_files'].get(rel)==h and pilot.sha(trial/'job'/rel)==h,'Qualified source/module changed: '+rel)
        checked[rel]=h
    pilot.require(pilot.read(trial/'job/profile_policy_input.json')==pilot.read(plan['public_input']),'Prepared source context differs')
    pilot.write(out/'preflight.json',dict(status='PREPARED_QUALIFIED_BYTES_UNCHANGED',plan=pilot.artifact(path),run=pilot.artifact(trial/'run.json'),checked_native_files=checked,task_criteria_changed=False,new_model_calls=0,compatibility=pilot.artifact(out/'runtime_compatibility.json')))
    return dict(status='PREPARED_QUALIFIED_BYTES_UNCHANGED',clip_id=plan['clip_id'],files=len(checked))


def install_compatible_command():
    pilot.command=command


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);a=p.parse_args()
    for row in pilot.read(a.cohort/'selection.json')['cases']:
        print(json.dumps(preflight(row['plan'])),flush=True)
