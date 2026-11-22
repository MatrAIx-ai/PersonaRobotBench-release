"""Retain an aborted original ARCTIC trial as raw bytes, without decoding repair.

This is an explicit incomplete-run evidence bundle, never a scoring archive or
recovered episode. In particular, an unclosed gzip is copied byte-for-byte.
"""
import argparse
import json
from pathlib import Path
import shutil
import arctic_persona_pilot as common


def copy_tree(source, destination):
    files=[]
    for path in sorted(source.rglob('*')):
        common.require(not path.is_symlink(),'Nonregular evidence cannot be silently omitted')
        if path.is_dir(): continue
        common.require(path.is_file() and not path.is_symlink(),'Nonregular evidence cannot be silently omitted')
        if path.name.endswith('.lock'): continue
        relative=path.relative_to(source);target=destination/relative
        before=common.artifact(path);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        common.require(common.artifact(path)==before and common.sha(target)==before['sha256'],
                       'Original evidence changed during retention')
        files.append({**before,'stored_relative':str(target.relative_to(destination.parent))})
    return files


def retain(run_path,plan_path,out):
    common.require(not out.exists(),'Fresh incomplete-run bundle required')
    run=json.loads(run_path.read_text());plan=json.loads(plan_path.read_text())
    common.require(run['status']=='ERROR' and run['valid_executions']==0 and
                   run['clip_id']==plan['source'] and
                   run_path.parent.parent.resolve()==Path(plan['output_root']).resolve(),
                   'Exact original invalid source run and prelaunch plan required')
    for ref in plan['inputs']: common.verify(ref)
    launch=plan_path.parent/'launch_receipt.json'
    common.require(json.loads(launch.read_text())['plan']==common.artifact(plan_path),
                   'Original actual launch differs from frozen plan')
    events_path=run_path.parent/'arctic/episode/autonomous_events.json'
    events=json.loads(events_path.read_text())
    invocations=sorted((run_path.parent/'arctic/job/inference').glob('*/invocation.json'))
    identities=[json.loads(p.read_text()) for p in invocations]
    common.require(len({r['request_id']for r in identities})==len(identities) and
                   all(r['backend']=='codex' and r['model']=='gpt-6-astra' and
                       r['reasoning_effort']=='medium' for r in identities),'Invocation identity differs')
    executed={r['request_id']for r in events};all_ids={r['request_id']for r in identities}
    common.require(executed<=all_ids,'Accepted action has no retained original invocation')
    out.mkdir(parents=True)
    files=copy_tree(run_path.parent,out/'files')
    extra=[]
    for source,name in [(plan_path,'prelaunch_plan.json'),(launch,'original_launch.json'),
                        (plan_path.parent/'actual_batch.log','original_batch.log')]:
        before=common.artifact(source);shutil.copyfile(source,out/name)
        common.require(common.artifact(source)==before and common.sha(out/name)==before['sha256'],
                       'Original closure input changed')
        extra.append({**before,'stored_relative':name})
    report={'schema':'arctic.persona20.incomplete_original_run_evidence/1',
        'status':'RETAINED_INCOMPLETE_ORIGINAL_RUN_RAW_BYTES','clip_id':run['clip_id'],
        'source_run':common.artifact(run_path),'prelaunch_plan':common.artifact(plan_path),
        'original_status':'ERROR','valid_executions':0,'task_success':None,
        'persona_constraints_pass':None,'physical_quality':None,
        'original_failure_reason':run['failure_reason'],'actual_model_invocations':len(identities),
        'accepted_decision_ids':sorted(executed),'accepted_decisions':len(executed),
        'accepted_actions':len(events),'invoked_without_accepted_actions':sorted(all_ids-executed),
        'trace_bytes_rewritten':False,'original_base_archive_modified':False,
        'excluded_from_byte_capture':['ephemeral files ending .lock; no actions, requests, responses or trace files excluded'],
        'trace_retention_scope':'First immutable byte capture after abort; a complete original native trace hash/verification is unavailable. No decoder repair, frame filtering or outcome score is performed.',
        'files':files+extra,'new_model_calls':0,'new_simulations':0,'new_replays':0}
    for row in report['files']:
        common.require(common.sha(out/row['stored_relative'])==row['sha256'] and
                       common.artifact(row['path'])=={k:row[k] for k in ('path','sha256','bytes')},
                       'Final original/copy closure differs')
    common.write(out/'manifest.json',report)
    print(json.dumps({'manifest':str(out/'manifest.json'),'files':len(report['files']),
        'model_invocations':len(identities),'accepted_actions':len(events),'valid_executions':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','plan','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();retain(a.run.resolve(),a.plan.resolve(),a.out.resolve())
