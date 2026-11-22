"""Retain an aborted original ARCTIC trial as raw bytes, without decoding repair.

This is an explicit incomplete-run evidence bundle, never a scoring archive or
recovered episode. In particular, an unclosed gzip is copied byte-for-byte.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import arctic_persona_pilot as common


def read_bound(path, records):
    raw=path.read_bytes()
    records.append({'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
    return json.loads(raw)


def verify_parsed(records):
    for ref in records:common.verify(ref)


def copy_tree(source, destination):
    common.require(not destination.resolve().is_relative_to(source.resolve()),'Output cannot be inside original run')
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
    common.require(not out.resolve().is_relative_to(run_path.parent.resolve()),'Output cannot be inside original run')
    parsed=[]
    run=read_bound(run_path,parsed);plan=read_bound(plan_path,parsed)
    common.require(run['status']=='ERROR' and run['valid_executions']==0 and
                   run['clip_id']==plan['source'] and
                   run_path.parent.parent.resolve()==Path(plan['output_root']).resolve(),
                   'Exact original invalid source run and prelaunch plan required')
    for ref in plan['inputs']: common.verify(ref)
    launch=plan_path.parent/'launch_receipt.json'
    common.require(read_bound(launch,parsed)['plan']==parsed[1],
                   'Original actual launch differs from frozen plan')
    events_path=run_path.parent/'arctic/episode/autonomous_events.json'
    events=read_bound(events_path,parsed)
    invocations=sorted((run_path.parent/'arctic/job/inference').glob('*/invocation.json'))
    identities=[read_bound(p,parsed) for p in invocations]
    common.require(len({r['request_id']for r in identities})==len(identities) and
                   all(r['backend']=='codex' and r['model']=='gpt-6-astra' and
                       r['reasoning_effort']=='medium' for r in identities),'Invocation identity differs')
    executed={r['request_id']for r in events};all_ids={r['request_id']for r in identities}
    common.require(executed<=all_ids,'Accepted action has no retained original invocation')
    verify_parsed(parsed)
    out.mkdir(parents=True)
    files=copy_tree(run_path.parent,out/'files')
    extra=[]
    for source,name in [(plan_path,'prelaunch_plan.json'),(launch,'original_launch.json'),
                        (plan_path.parent/'actual_batch.log','original_batch.log'),
                        (Path(__file__),'retention_helper.py')]:
        before=common.artifact(source);shutil.copyfile(source,out/name)
        common.require(common.artifact(source)==before and common.sha(out/name)==before['sha256'],
                       'Original closure input changed')
        extra.append({**before,'stored_relative':name})
    copied={row['path']:row for row in files+extra}
    for ref in parsed:
        common.require(ref['path'] in copied and all(copied[ref['path']][k]==ref[k]for k in ('path','sha256','bytes')),
                       'Parsed input bytes differ from retained bytes')
    verify_parsed(parsed)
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
        'files':files+extra,'parsed_inputs_bound_before_and_after_copy':parsed,
        'retention_helper':common.artifact(__file__),'new_model_calls':0,'new_simulations':0,'new_replays':0}
    for row in report['files']:
        common.require(common.sha(out/row['stored_relative'])==row['sha256'] and
                       common.artifact(row['path'])=={k:row[k] for k in ('path','sha256','bytes')},
                       'Final original/copy closure differs')
    common.write(out/'manifest.json',report)
    print(json.dumps({'manifest':str(out/'manifest.json'),'files':len(report['files']),
        'model_invocations':len(identities),'accepted_actions':len(events),'valid_executions':0}))


def verify_bundle(path,expected,out):
    """Bind prior retained bytes to recomputed metadata without rewriting them."""
    manifest_bytes=path.read_bytes()
    common.require(not out.exists() and hashlib.sha256(manifest_bytes).hexdigest()==expected,'Fresh output and exact original bundle hash required')
    value=json.loads(manifest_bytes);files=value['files'];by_path={r['path']:r for r in files}
    def checked_bytes(ref):
        row=by_path[ref['path']];stored=path.parent/row['stored_relative'];raw=stored.read_bytes()
        common.require(hashlib.sha256(raw).hexdigest()==row['sha256']==ref['sha256'] and len(raw)==row['bytes']==ref['bytes'],
                       'Stored parsed input differs')
        return raw
    for row in files:
        common.verify({k:row[k]for k in ('path','sha256','bytes')})
        common.require(common.sha(path.parent/row['stored_relative'])==row['sha256'],'Retained copy changed')
    run=json.loads(checked_bytes(value['source_run']));plan=json.loads(checked_bytes(value['prelaunch_plan']))
    events_row=next(r for r in files if r['stored_relative']=='files/arctic/episode/autonomous_events.json')
    events=json.loads(checked_bytes(events_row))
    invocation_rows=[r for r in files if '/arctic/job/inference/' in r['stored_relative'] and r['stored_relative'].endswith('/invocation.json')]
    identities=[json.loads(checked_bytes(r))for r in invocation_rows]
    request_ids=[r['request_id']for r in identities];accepted={r['request_id']for r in events}
    common.require(run['status']=='ERROR' and run['valid_executions']==0 and run['clip_id']==plan['source']==value['clip_id'],
                   'Retained source/status binding differs')
    common.require(len(set(request_ids))==len(request_ids)==value['actual_model_invocations'] and
        len(events)==value['accepted_actions'] and len(accepted)==value['accepted_decisions'] and
        sorted(accepted)==value['accepted_decision_ids'] and sorted(set(request_ids)-accepted)==value['invoked_without_accepted_actions'],
        'Metadata differs from retained original JSON bytes')
    for row in files:
        common.verify({k:row[k]for k in ('path','sha256','bytes')})
        common.require(common.sha(path.parent/row['stored_relative'])==row['sha256'],'Evidence changed during closure')
    common.require(common.sha(path)==expected,'Original bundle manifest changed')
    common.write(out,{'status':'PASS_RETAINED_RAW_BYTES_AND_PARSED_METADATA_RECOMPUTATION',
        'bundle':common.artifact(path),'files_rehashed_before_and_after':len(files),
        'source':value['clip_id'],'original_valid_executions':0,'task_success':None,'persona_constraints_pass':None,
        'actual_model_invocations':len(identities),'accepted_actions':len(events),'accepted_decisions':len(accepted),
        'original_files_or_manifest_modified':False,'trace_decoded_or_repaired':False,
        'verifier':common.artifact(__file__),'new_models':0,'new_simulations':0})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','plan','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();retain(a.run.resolve(),a.plan.resolve(),a.out.resolve())
