"""Bounded CPU-only inventory watcher for explicitly configured B07 batches.

Never starts SDK/model/physics, repairs attempts, adds retained attempts or
guesses pending counts. A complete durable CLI archive is required before audit.
Unexpected new actual candidates and unsupported schemas stop only that batch
for root review. Existing historical paths are recorded as a scope baseline.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import audit_b07_actual_attempt_inventory as inventory


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save(path,value,exclusive=False):
    path=Path(path)
    if exclusive:
        with path.open('x') as stream:
            json.dump(value,stream,indent=2)
    else:
        temp=path.with_name(path.name+'.tmp')
        temp.write_text(json.dumps(value,indent=2)+'\n')
        temp.replace(path)


def actual_candidate(e):
    mode=str(e.get('mode','')).lower()
    reported=e.get('completed_model_turns',e.get('model_calls',0)) or 0
    if e.get('status')=='PREPARED_NOT_EXECUTED' and reported==0:
        return False
    control=e.get('fresh_astra_inference') is False or any(x in mode for x in ('retained','idle','control','diagnostic','engineering','calibration'))
    return (not control and mode=='external') or reported>0


def check_extras(root,entries,baseline):
    expected={str(Path(e['episode']).resolve()) for e in entries}
    known=baseline['existing_episode_sha256']
    extra=[]
    for entry in entries:
        for ep in (root/f'outputs/v2d_tasks/clip_{entry["id"]}').glob('*/episode.json'):
            path=str(ep.resolve())
            if path in expected:
                continue
            digest=sha(ep)
            if known.get(path)==digest:
                continue
            e=read(ep)
            if actual_candidate(e):
                extra.append(dict(id=entry['id'],episode=path,episode_sha256=digest,status=e.get('status'),
                    reported_completed_turns=e.get('completed_model_turns'),
                    reason='New or changed nonselected external candidate;do not omit or auto-add it'))
    return extra


def ready(entry):
    ep=Path(entry['episode']);case=Path(entry['case']);cli=Path(entry['cli_root'])
    required=[ep,Path(entry['worker_status']),case/'astra_binding.private.json',
              case/'raw_cli_event_bindings.json',cli.parent/'private_manifest.json']
    missing=[str(p) for p in required if not p.exists()]
    if ep.exists():
        e=read(ep)
        if e.get('status') in ('ENGINEERING_ERROR','MODEL_ACTION_REJECTED'):
            raise inventory.UnsupportedActualAttempt('Exceptional actual attempt requires root review;never guess zero:'+str(ep))
        if e.get('status')!='MEASURED_POLICY_EPISODE':
            return False,dict(reason='ACTUAL_EPISODE_NOT_TERMINAL',episode_status=e.get('status'),counts=None)
    if missing:
        return False,dict(reason='DURABLE_EVIDENCE_NOT_COMPLETE',missing=missing,counts=None)
    worker=read(entry['worker_status'])
    if worker.get('status')!='COMPLETE':
        return False,dict(reason='WORKER_NOT_COMPLETE',worker_status=worker.get('status'),counts=None)
    manifest=read(cli.parent/'private_manifest.json')
    listed={}
    for row in manifest['files']:
        if row['path'].startswith('public_cli/'):
            if row['path'] in listed:
                raise inventory.InventoryError('Duplicate durable archive path')
            target=cli.parent/row['path']
            if not target.resolve().is_relative_to(cli.parent.resolve()):
                raise inventory.InventoryError('Archive path escapes its private directory')
            if not target.is_file() or target.stat().st_size!=row['bytes'] or sha(target)!=row['sha256']:
                raise inventory.InventoryError('Durable archive marker/file hash mismatch:'+row['path'])
            listed[row['path']]=row['sha256']
    actual={str(p.relative_to(cli.parent)) for p in cli.rglob('*') if p.is_file()}
    if set(listed)!=actual:
        raise inventory.InventoryError('Durable public_cli marker does not cover every archived file')
    return True,dict(archive_manifest_sha256=sha(cli.parent/'private_manifest.json'),archive_cli_files=len(listed))


def independent_receipt(entries,report,public,manifest_path,report_path,public_path):
    direct_calls=0;direct_frames=0
    for entry in entries:
        for events in Path(entry['cli_root']).glob('inference_*/events.jsonl'):
            direct_calls+=sum(json.loads(line).get('type')=='turn.completed' for line in events.read_text().splitlines() if line.strip())
        with np.load(Path(entry['episode']).parent/'measured_state.npz',allow_pickle=False) as z:
            direct_frames+=len(z['time_s'])
    if direct_calls!=report['totals']['all_actual']['actual_calls'] or direct_frames!=report['totals']['all_actual']['recorded_physics_frames']:
        raise inventory.InventoryError('Independent raw event/frame totals differ')
    if len(entries)!=6 or not all(e['selected_final'] for e in entries) or report['totals']['retained_additional']['attempts']:
        raise inventory.InventoryError('Unexpected extra/nonselected attempt;requires root review')
    selected={str(row['id']):row['hash']['episode_sha256'] for row in report['attempts'] if row['selected_final']}
    checks=[]
    for entry in entries:
        record=Path(entry['case'])/'evaluation_record.private.json'
        if record.exists():
            if read(record)['episode_sha256']!=selected[str(entry['id'])]:
                raise inventory.InventoryError('Selected final record episode differs')
            checks.append(dict(id=entry['id'],record_binding='MATCH'))
        else:
            checks.append(dict(id=entry['id'],record_binding='NOT_YET_WRITTEN_NOT_REQUIRED_FOR_ACTUAL_COUNT'))
    return dict(status='PASS',independent_actual_calls=direct_calls,independent_recorded_frames=direct_frames,
        all_entries_selected=True,selected_episode_sha256=selected,optional_final_record_checks=checks,
        hash=dict(manifest=sha(manifest_path),report=sha(report_path),public_summary=sha(public_path),
            auditor=sha(inventory.__file__),watcher=sha(__file__)),
        public_summary_matches_report=inventory.public_summary(report)==public,
        inventory_only_not_delivery_acceptance=True,
        work=dict(gpu_runs=0,new_model_calls=0,new_physics_steps=0,original_attempts_modified=False))


def process_batch(config,root,auditor_sha,episode_auditor_sha):
    out=Path(config['inventory_directory'])
    manifest=out/'actual_attempt_manifest.private.json'
    entries=read(manifest)['entries']
    baseline=read(out/'watcher_baseline.private.json')
    state=dict(schema='b07_actual_inventory_watcher_batch.v1',owner_pid=os.getpid(),
        observed_at_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(manifest),
        auditor_sha256=auditor_sha,case_counts_pending_are_not_zero=True)
    if state['manifest_sha256']!=config['manifest_sha256']:
        raise inventory.InventoryError('Frozen manifest changed;no implicit scope update')
    extra=check_extras(root,entries,baseline)
    if extra:
        state.update(status='BLOCKED_UNLISTED_ACTUAL_CANDIDATE',unexpected_actual_candidates=extra,totals=None)
        save(out/'watcher_status.private.json',state)
        return state
    if (out/'verification_receipt.private.json').exists():
        receipt=read(out/'verification_receipt.private.json')
        if (receipt['hash']['manifest']!=sha(manifest) or receipt['hash']['auditor']!=auditor_sha
                or receipt['hash']['report']!=sha(out/'inventory_report.private.json')
                or receipt['hash']['public_summary']!=sha(out/'inventory_summary.public.json')):
            raise inventory.InventoryError('Completed inventory receipt/input changed')
        report=read(out/'inventory_report.private.json')
        state.update(status='COMPLETE_ACTUAL_INVENTORY',totals=report['totals'])
        save(out/'watcher_status.private.json',state)
        return state
    pending=[];complete=[]
    single=out/'entry_audits'
    single.mkdir(exist_ok=True)
    for entry in entries:
        prefix=single/f'clip_{entry["id"]}'
        receipt=prefix.with_suffix('.receipt.private.json')
        if receipt.exists():
            r=read(receipt)
            if (r['entry_sha256']!=canonical(entry) or r['auditor_sha256']!=auditor_sha
                    or r['episode_sha256']!=sha(entry['episode'])
                    or r['report_sha256']!=sha(prefix.with_suffix('.report.private.json'))):
                raise inventory.InventoryError('Previously audited actual attempt changed')
            complete.append(entry['id'])
            continue
        ok,detail=ready(entry)
        if not ok:
            pending.append(dict(id=entry['id'],**detail))
            continue
        report=inventory.audit([entry])
        if (sha(inventory.__file__)!=auditor_sha or
                sha(Path(inventory.__file__).with_name('audit_b07_astra_evidence.py'))!=episode_auditor_sha):
            raise inventory.InventoryError('Auditor changed during CPU audit')
        private=prefix.with_suffix('.report.private.json');public=prefix.with_suffix('.summary.public.json')
        save(private,report,True);save(public,inventory.public_summary(report),True)
        save(receipt,dict(status='PASS',entry_sha256=canonical(entry),auditor_sha256=auditor_sha,
            episode_sha256=sha(entry['episode']),report_sha256=sha(private),
            actual_calls=report['totals']['all_actual']['actual_calls'],
            recorded_frames=report['totals']['all_actual']['recorded_physics_frames'],**detail),True)
        complete.append(entry['id'])
    if pending:
        state.update(status='WAITING_FOR_ACTUAL_DURABLE_EVIDENCE',verified_entry_ids=complete,pending=pending,totals=None)
        save(out/'watcher_status.private.json',state)
        return state
    report=inventory.audit(entries)
    if (sha(inventory.__file__)!=auditor_sha or
            sha(Path(inventory.__file__).with_name('audit_b07_astra_evidence.py'))!=episode_auditor_sha):
        raise inventory.InventoryError('Auditor changed during group audit')
    public=inventory.public_summary(report)
    private_path=out/'inventory_report.private.json';public_path=out/'inventory_summary.public.json'
    save(private_path,report,True);save(public_path,public,True)
    receipt=independent_receipt(entries,report,public,manifest,private_path,public_path)
    save(out/'verification_receipt.private.json',receipt,True)
    save(out/'summary.json',dict(status='VALIDATED_ACTUAL_ATTEMPT_COUNTS',totals=report['totals'],
        hash=receipt['hash'],inventory_only_not_delivery_acceptance=True),True)
    state.update(status='COMPLETE_ACTUAL_INVENTORY',totals=report['totals'])
    save(out/'watcher_status.private.json',state)
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--max-seconds',type=int,default=28800)
    parser.add_argument('--interval',type=int,default=30)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    if not 1<=args.max_seconds<=43200 or not 5<=args.interval<=60:
        raise ValueError('Bounded wallclock<=12h and poll interval5..60s required')
    config=read(args.config);root=Path(config['root']);state_dir=args.config.parent
    auditor_sha=sha(inventory.__file__);episode_auditor=Path(inventory.__file__).with_name('audit_b07_astra_evidence.py')
    episode_auditor_sha=sha(episode_auditor);watcher_sha=sha(__file__)
    if auditor_sha!=config['auditor_sha256'] or episode_auditor_sha!=config['episode_auditor_sha256']:
        raise inventory.InventoryError('Frozen CPU audit implementation differs')
    started=time.monotonic();loops=0;blocked={}
    while True:
        if sha(inventory.__file__)!=auditor_sha or sha(episode_auditor)!=episode_auditor_sha or sha(__file__)!=watcher_sha:
            raise inventory.InventoryError('Live CPU watcher/auditor source changed')
        loops+=1;states=[]
        for batch in config['batches']:
            name=batch['batch']
            if name in blocked:
                states.append(blocked[name]);continue
            try:
                state=process_batch(batch,root,auditor_sha,episode_auditor_sha)
            except (inventory.InventoryError,KeyError,ValueError,FileNotFoundError) as error:
                state=dict(status='BLOCKED_ACTUAL_INVENTORY_REVIEW_REQUIRED',owner_pid=os.getpid(),
                    error_type=type(error).__name__,reason=str(error),totals=None,
                    real_calls_not_guessed_zero=True)
                save(Path(batch['inventory_directory'])/'watcher_status.private.json',state)
            state['batch']=name
            if state['status'].startswith('BLOCKED_'):
                blocked[name]=state
            states.append(state)
        finished=all(s['status']=='COMPLETE_ACTUAL_INVENTORY' or s['status'].startswith('BLOCKED_') for s in states)
        elapsed=time.monotonic()-started
        status='COMPLETE' if all(s['status']=='COMPLETE_ACTUAL_INVENTORY' for s in states) else ('STOPPED_REQUIRES_ROOT_REVIEW' if finished else 'WATCHING')
        if not finished and elapsed>=args.max_seconds:
            status='DEADLINE_REACHED_NO_PENDING_COUNTS_GUESSED'
        snapshot=dict(status=status,owner_pid=os.getpid(),elapsed_seconds=elapsed,maximum_seconds=args.max_seconds,
            iterations=loops,batches=states,auditor_sha256=auditor_sha,watcher_sha256=watcher_sha,
            bounded_work='At most24single-entryaudits+4completegroupaudits;cachedentryreceiptsnotreauditedeachpoll',
            work=dict(gpu_runs=0,new_model_calls=0,new_physics_steps=0,original_attempts_modified=False))
        save(state_dir/'watcher_status.private.json',snapshot)
        if finished or args.once or elapsed>=args.max_seconds:
            print(json.dumps(dict(status=status,owner_pid=os.getpid(),batches=[dict(batch=s['batch'],status=s['status']) for s in states])))
            return
        time.sleep(args.interval)


if __name__=='__main__':
    main()
