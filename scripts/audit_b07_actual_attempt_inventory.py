"""Count explicitly listed, unique actual Astra attempts from retained evidence.

Counts are derived from completed raw CLI turns, not evaluation-record builder
counters or selected-final status. This v1 supports complete measured external
episodes. Real external attempts with exceptional/nonterminal schemas block
publication instead of being dropped or guessed to have zero calls.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from audit_b07_astra_evidence import episode_audit


class InventoryError(ValueError):
    pass


class UnsupportedActualAttempt(InventoryError):
    pass


class ControlAttemptRejected(InventoryError):
    pass


class DuplicateAttemptRejected(InventoryError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def option(command,flag):
    if not isinstance(command,list) or command.count(flag)!=1:
        raise InventoryError('Exactly one worker argument required:'+flag)
    return command[command.index(flag)+1]


def episode_path(value):
    path=Path(value).resolve(strict=True)
    if path.is_dir():
        path=path/'episode.json'
    if path.name!='episode.json' or not path.is_file():
        raise InventoryError('An actual episode.json is required;builder records are not attempts')
    return path


def classify(e):
    mode=str(e.get('mode','')).lower()
    no_inference=(e.get('fresh_astra_inference') is False or
        any(word in mode for word in ('retained','idle','control','diagnostic','engineering')))
    reported=e.get('completed_model_turns',e.get('model_calls'))
    if no_inference:
        if reported not in (None,0):
            raise UnsupportedActualAttempt('Contradictory control/actual-call schema;do not count as zero')
        raise ControlAttemptRejected('Retained/idle/engineering control has no new actual inference')
    if e.get('status')!='MEASURED_POLICY_EPISODE' or mode!='external':
        raise UnsupportedActualAttempt(
            'External actual/nonterminal/exceptional schema unsupported by v1;publication blocked;'
            f'status={e.get("status")},mode={e.get("mode")},reported_completed_turns={reported};'
            'real completed CLI calls must not be silently discarded or guessed zero')


def normalize(entries):
    if not isinstance(entries,list) or not entries:
        raise InventoryError('A nonempty explicit entries list is required')
    required={'id','episode','case','worker_status','cli_root','selected_final'}
    normalized=[]
    paths=set();selected_ids=set()
    for entry in entries:
        if not isinstance(entry,dict) or set(entry)!=required:
            raise InventoryError('Each entry must contain exactly:'+','.join(sorted(required)))
        if type(entry['id']) is not int or type(entry['selected_final']) is not bool:
            raise InventoryError('id must be integer and selected_final must be boolean')
        ep=episode_path(entry['episode']);e=read(ep)
        classify(e)
        if e.get('id')!=entry['id']:
            raise InventoryError('Manifest ID differs from actual episode')
        if ep in paths:
            raise DuplicateAttemptRejected('Duplicate episode path:'+str(ep))
        digest=sha(ep)
        trace=sha(ep.parent/'measured_state.npz')
        if trace!=e.get('trace_sha256'):
            raise InventoryError('Actual trace hash differs from episode')
        if entry['selected_final'] and entry['id'] in selected_ids:
            raise InventoryError('More than one selected-final attempt for one ID')
        paths.add(ep)
        if entry['selected_final']:
            selected_ids.add(entry['id'])
        normalized.append(dict(entry,episode=ep,case=Path(entry['case']).resolve(strict=True),
            worker_status=Path(entry['worker_status']).resolve(strict=True),
            cli_root=Path(entry['cli_root']).resolve(strict=True),
            metadata=e,episode_sha256=digest,trace_sha256=trace))
    return normalized


def indexed_directories(root,prefix):
    rows=[]
    for path in root.iterdir():
        if path.is_dir() and path.name.startswith(prefix+'_'):
            match=re.fullmatch(prefix+r'_(\d{3})',path.name)
            if not match:
                raise InventoryError('Unexpected raw archive index directory:'+path.name)
            rows.append(int(match.group(1)))
    return sorted(rows)


def audit_attempt(entry):
    ep,case,cli=entry['episode'],entry['case'],entry['cli_root']
    e=entry['metadata'];folder=ep.parent
    budget=e.get('max_decisions');reported=e.get('completed_model_turns')
    if (type(budget) is not int or type(reported) is not int or not 1<=reported<=budget
            or e.get('model_calls')!=reported or e.get('executed_action_segments')!=reported
            or len(e.get('actions',[]))!=reported):
        raise UnsupportedActualAttempt('Complete external call/action schema inconsistent;not zero calls')
    original_binding=read(case/'astra_binding.private.json')
    fresh_binding=episode_audit(ep)
    if (fresh_binding!=original_binding or fresh_binding.get('id')!=entry['id']
            or fresh_binding.get('episode_sha256')!=entry['episode_sha256']
            or fresh_binding.get('verified_completed_turns')!=reported
            or fresh_binding.get('local_evidence_bindings_verified') is not True):
        raise InventoryError('Fresh full episode/input/image/prompt/action binding audit differs or fails')
    worker=read(entry['worker_status']);command=worker.get('command')
    worker_episode=Path(worker['episode']).resolve()
    if worker_episode.name=='episode.json':
        worker_episode=worker_episode.parent
    if (worker.get('status')!='COMPLETE' or worker.get('completed_calls')!=reported
            or worker.get('engine_returncode')!=0 or worker.get('model')!='gpt-6-astra'
            or worker.get('reasoning_effort')!='medium' or worker_episode!=folder
            or Path(option(command,'--output')).resolve()!=folder
            or int(option(command,'--id'))!=entry['id']
            or int(option(command,'--max-decisions'))!=budget
            or float(option(command,'--horizon'))!=e['horizon_s']
            or option(command,'--mode')!='external'):
        raise InventoryError('Terminal worker does not bind this actual episode/ID/budget/turn count')
    if sha(cli/'worker_status.json')!=sha(entry['worker_status']):
        raise InventoryError('Archived worker differs from explicit worker evidence')
    expected=list(range(reported))
    if indexed_directories(cli,'packet')!=expected or indexed_directories(cli,'inference')!=expected:
        raise InventoryError('Archive indices do not exactly cover completed actual turns')
    recorded_cli=read(case/'raw_cli_event_bindings.json')
    if [r['index'] for r in recorded_cli['turns']]!=expected:
        raise InventoryError('Retained raw CLI binding report indices differ')
    turns=[]
    for index in expected:
        inference=cli/f'inference_{index:03d}'
        packet=cli/f'packet_{index:03d}'
        exchange=folder/'policy_exchange'/f'{index:03d}'
        receipt=read(inference/'invocation.json');bound=recorded_cli['turns'][index]
        events=[json.loads(line) for line in (inference/'events.jsonl').read_text().splitlines() if line.strip()]
        completed=sum(event.get('type')=='turn.completed' for event in events)
        bad_event=any(event.get('type') in ('turn.failed','error') or
            (event.get('type','').startswith('item.') and
             event.get('item',{}).get('type') not in ('agent_message','reasoning')) for event in events)
        if (completed!=1 or bad_event or receipt.get('status')!='INFERENCE_COMPLETE_NOT_EXECUTED'
                or receipt.get('cli_invocations')!=1 or receipt.get('returncode')!=0
                or receipt.get('completed_model_turns')!=1 or receipt.get('model_turn_started') is not True
                or receipt.get('model')!='gpt-6-astra' or receipt.get('reasoning_effort')!='medium'):
            raise UnsupportedActualAttempt('Raw CLI invocation/turn schema unsupported or failed;do not guess counts')
        files={
            'archive_invocation':inference/'invocation.json','episode_invocation':exchange/'invocation.json',
            'events':inference/'events.jsonl','archive_action':inference/'action.json',
            'episode_action':exchange/'action.json','archive_camera':inference/'robot_camera.png',
            'packet_camera':packet/'observation.png','episode_camera':exchange/'observation.png',
            'packet_request':packet/'request.json','episode_request':exchange/'request.json',
            'public_input':inference/'public_input.json','prompt':inference/'prompt.txt',
            'validated_action':inference/'validated_action.json'}
        hashes={name:sha(path) for name,path in files.items()}
        expectations={
            'archive_action':receipt['response_sha256'],'episode_action':receipt['response_sha256'],
            'archive_camera':receipt['image_sha256'],'packet_camera':receipt['image_sha256'],
            'episode_camera':receipt['image_sha256'],'packet_request':receipt['input_sha256'],
            'episode_request':receipt['input_sha256'],'public_input':receipt['public_input_sha256'],
            'prompt':receipt['prompt_sha256'],'events':bound['events_sha256'],
            'archive_invocation':bound['invocation_sha256'],'episode_invocation':bound['invocation_sha256']}
        if any(hashes[name]!=wanted for name,wanted in expectations.items()):
            raise InventoryError('Archived/original raw artifact hash differs at actual turn:'+str(index))
        if bound['completed_turns']!=1 or bound['no_tool_event'] is not True:
            raise InventoryError('Prior raw CLI protocol binding differs')
        action=read(inference/'action.json')
        messages=[event['item']['text'] for event in events if event.get('type')=='item.completed'
                  and event.get('item',{}).get('type')=='agent_message']
        if (read(inference/'validated_action.json')!=action or e['actions'][index]['action']!=action
                or not messages or json.loads(messages[-1])!=action):
            raise InventoryError('Raw CLI final response does not bind executed/validated action')
        turns.append(dict(index=index,actual_completed_cli_calls=completed,hashes=hashes))
    calls=sum(row['actual_completed_cli_calls'] for row in turns)
    if calls!=reported:
        raise InventoryError('Independent completed raw CLI sum differs')
    with np.load(folder/'measured_state.npz',allow_pickle=False) as z:
        clock=z['time_s'];frames=len(clock)
        if not frames or not np.isfinite(clock).all() or not np.all(np.diff(clock)>0):
            raise UnsupportedActualAttempt('Measured clock schema invalid;real calls must not be omitted')
    return dict(id=entry['id'],selected_final=entry['selected_final'],
        selected_final_eligible=True,eligibility_scope='Complete actual external episode;not delivery/physical/persona acceptance',
        status=dict(episode=e['status'],Task=e.get('task_status'),Persona=e.get('persona_status'),
                    raw_PhysicalQuality=e.get('physical_quality')),
        actual_calls=calls,recorded_physics_frames=frames,
        hash=dict(episode_sha256=entry['episode_sha256'],trace_sha256=entry['trace_sha256'],
            source_binding_sha256=sha(case/'astra_binding.private.json'),worker_sha256=sha(entry['worker_status']),
            raw_cli_binding_sha256=sha(case/'raw_cli_event_bindings.json'),
            cli_invocation_sha256=sorted(turn['hashes']['archive_invocation'] for turn in turns),
            cli_event_sha256=sorted(turn['hashes']['events'] for turn in turns)),
        private_log_paths=dict(episode=str(ep),worker_status=str(entry['worker_status']),
            source_binding=str(case/'astra_binding.private.json'),raw_cli_binding=str(case/'raw_cli_event_bindings.json'),
            broker=str(case/'broker.log')),
        cli_root=str(cli),turns=turns,provider_attestation_claimed=False,
        raw_journal_scope_note='episode_audit checks policy_exchange only;explicit archived raw CLI journals verified separately')


def totals(rows):
    return dict(attempts=len(rows),ids=sorted({row['id'] for row in rows}),
        actual_calls=sum(row['actual_calls'] for row in rows),
        recorded_physics_frames=sum(row['recorded_physics_frames'] for row in rows))


def require_independent_cli(rows):
    """Identical physical outcomes do not identify a repeated inference."""
    seen_events=set();seen_receipts=set()
    for row in rows:
        for turn in row['turns']:
            event,receipt=turn['hashes']['events'],turn['hashes']['archive_invocation']
            if event in seen_events or receipt in seen_receipts:
                raise DuplicateAttemptRejected('A raw CLI event journal or receipt is being counted twice')
            seen_events.add(event);seen_receipts.add(receipt)
    groups={}
    for row in rows:
        groups.setdefault(row['hash']['trace_sha256'],[]).append(row)
    return [dict(trace_sha256=digest,actual_attempts=len(values),
        ids=[row['id'] for row in values],independent_raw_cli_verified=True,
        cli_invocation_sha256=sorted(value for row in values for value in row['hash']['cli_invocation_sha256']),
        scope='Same trace is allowed only after every distinct actual CLI receipt/event independently passes;not duplicate billing.')
        for digest,values in sorted(groups.items()) if len(values)>1]


def audit(entries):
    normalized=normalize(entries)
    rows=[audit_attempt(entry) for entry in normalized]
    same_trace_groups=require_independent_cli(rows)
    selected=[row for row in rows if row['selected_final']]
    retained=[row for row in rows if not row['selected_final']]
    return dict(schema='b07_actual_attempt_inventory.v1',status='VALIDATED_EXPLICIT_ACTUAL_ATTEMPT_INVENTORY',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        scope='Only explicitly listed unique complete actual episodes;no global or unlisted/running attempt coverage claim',
        publication_counts_ready=True,delivery_acceptance=False,
        totals=dict(selected_final=totals(selected),retained_additional=totals(retained),all_actual=totals(rows)),
        attempts=rows,identical_trace_independent_attempt_groups=same_trace_groups,
        unsupported_exceptional_schema_policy='Block publication;never silently drop real calls or guess zero',
        auditor_sha256=sha(__file__),episode_auditor_sha256=sha(Path(__file__).with_name('audit_b07_astra_evidence.py')),
        audit_work=dict(gpu_runs=0,new_model_calls=0,new_physics_steps=0,original_files_modified=False))


def public_summary(report):
    def row(value):
        return dict(id=value['id'],status=value['status'],calls=value['actual_calls'],
            frames=value['recorded_physics_frames'],hash=value['hash'],private_log_paths=value['private_log_paths'])
    selected=sorted([v for v in report['attempts'] if v['selected_final']],key=lambda v:(v['id'],v['hash']['episode_sha256']))
    retained=sorted([v for v in report['attempts'] if not v['selected_final']],key=lambda v:(v['id'],v['hash']['episode_sha256']))
    def hashes(values):
        return dict(episode_sha256=sorted({v['hash']['episode_sha256'] for v in values}),
            trace_sha256=sorted({v['hash']['trace_sha256'] for v in values}),
            cli_invocation_sha256=sorted(h for v in values for h in v['hash']['cli_invocation_sha256']),
            cli_event_sha256=sorted(h for v in values for h in v['hash']['cli_event_sha256']))
    return dict(schema='b07_actual_attempt_inventory_summary.v1',status=report['status'],
        scope=report['scope'],totals=report['totals'],inventory_auditor_sha256=report['auditor_sha256'],
        hash=dict(selected_final=hashes(selected),retained_additional=hashes(retained),all_actual=hashes(selected+retained)),
        selected_final=[row(v) for v in selected],retained_additional=[row(v) for v in retained])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--public-output',type=Path)
    a=p.parse_args()
    if a.output.exists() or (a.public_output and a.public_output.exists()):
        raise FileExistsError('Never overwrite an existing inventory audit')
    try:
        manifest=read(a.manifest)
        entries=manifest['entries'] if isinstance(manifest,dict) else manifest
        result=audit(entries)
    except (InventoryError,KeyError,ValueError,FileNotFoundError) as error:
        result=dict(schema='b07_actual_attempt_inventory.v1',status='ACTUAL_INVENTORY_PUBLICATION_BLOCKED',
            publication_counts_ready=False,error_type=type(error).__name__,reason=str(error),totals=None,
            real_actual_calls_not_guessed_zero=True,public_summary_written=False,
            auditor_sha256=sha(__file__),audit_work=dict(gpu_runs=0,new_model_calls=0,new_physics_steps=0))
        with a.output.open('x') as stream:
            json.dump(result,stream,indent=2)
        print(json.dumps({key:result[key] for key in ('status','error_type','reason')}))
        raise SystemExit(1)
    with a.output.open('x') as stream:
        json.dump(result,stream,indent=2)
    if a.public_output:
        with a.public_output.open('x') as stream:
            json.dump(public_summary(result),stream,indent=2)
    print(json.dumps(dict(status=result['status'],totals=result['totals'])))
