"""Durable serial B12 execution. Run on Rocky with runtime.env sourced."""
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from b12_signing_ids import B12_IDS
from components_runtime import resolve_runtime
from astra_process import run_group

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/claims/B12_full_20261019'
PROGRESS = BASE/'progress.json'

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p, v):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,p)
def event(kind, **kw):
    with (BASE/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(utc=utc(),event=kind,**kw))+'\n');f.flush();os.fsync(f.fileno())
def save(state):
    records=list(state['records'].values())
    state.update(heartbeatUTC=utc(),reused=sum(r['status']=='REUSED' for r in records),
                 complete=sum(r['status'] in ('REUSED','COMPLETE') for r in records),
                 queued=sum(r['status']=='QUEUED' for r in records),
                 running=sum(r['status'] in ('RUNNING','VALIDATING') for r in records),
                 failed=sum(r['status']=='FAILED' for r in records),
                 blocked=sum(r['status']=='BLOCKED' for r in records),
                 pending_visual=sum(r['status']=='PENDING_VISUAL' for r in records))
    atomic(PROGRESS,state)
def execute(command, log, state, timeout=1800):
    # run_group owns descendants; this loop keeps durable heartbeat while waiting.
    import concurrent.futures
    with log.open('x') as output, concurrent.futures.ThreadPoolExecutor(1) as pool:
        future=pool.submit(run_group,command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,timeout=timeout)
        while not future.done():
            save(state);time.sleep(5)
        return future.result().returncode

def outage(folder):
    candidates=list(folder.rglob('stderr.log'))+list(folder.rglob('*.broker-error.json'))
    candidates += [p for p in [folder/'broker.log'] if p.exists()]
    for p in candidates:
        text=p.read_text(errors='replace')
        if re.search(r'usage limit|rate.limit|quota exceeded|insufficient_quota|not logged in|authentication.*fail|refresh.token.*fail|401 Unauthorized',text,re.I):
            return str(p)
    return None

def validate_render(run, out):
    r=read(out/'render_verification.json');e=run/'job/evidence'
    assert r['status']=='PASS_SAVED_STATE_RENDER'
    assert r['trace_sha256']==sha(e/'trace.json') and r['verification_sha256']==sha(e/'verification.json')
    assert r['video_sha256']==sha(out/'replay.mp4') and r['max_link_translation_readback_error_m']<1e-6
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(out/'replay.mp4')]))
    assert int(probe['streams'][0]['nb_read_frames'])==r['frames']
    from PIL import Image, ImageDraw, ImageStat
    sheet=Image.new('RGB',(480*len(r['snapshots']),390),'white');draw=ImageDraw.Draw(sheet)
    for i,snap in enumerate(r['snapshots']):
        im=Image.open(out/snap['path']).convert('RGB');assert max(ImageStat.Stat(im).stddev)>1
        im.thumbnail((480,360));sheet.paste(im,(480*i,30));draw.text((480*i+8,8),f"ID {read(run/'protocol.json')['clip']} t={snap['simulation_time_s']:.2f}s",fill='black')
    sheet.save(out/'contact_sheet.jpg')
    atomic(out/'media_validation.json',dict(status='PASS',ffprobe=probe,contact_sheet_sha256=sha(out/'contact_sheet.jpg'),render_receipt_sha256=sha(out/'render_verification.json')))

def reports(state):
    rows=[]
    for id in B12_IDS:
        r=state['records'][str(id)];ok=r['status'] in ('REUSED','COMPLETE','PENDING_VISUAL')
        rows.append(dict(id=id,status=r['status'],owner_acceptance='PASS_BY_OWNER_WAIVER' if ok else 'BLOCKED',automatic_task_success='NOT_EVALUATED',source_persona_success='N/A',artifact_path=r.get('artifact_path',''),visual_review=r.get('visual_review','PENDING'),reason=r.get('reason','')))
    atomic(BASE/'summary.json',dict(batch_status=state['batch_status'],records=rows))
    with (BASE/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (BASE/'summary.md').write_text('# B12 diagnostic batch\n\n'+state['batch_status']+'\n\nOwner waiver is not measured semantic success. Automatic task success NOT_EVALUATED; source persona N/A. Authored wrist mounts are uncalibrated. External publication pending.\n\n| ID | Status | Evidence | Reason |\n|---|---|---|---|\n'+''.join(f"| {r['id']} | {r['status']} | {r['artifact_path']} | {r['reason']} |\n" for r in rows))

def validate_state(state):
    assert BASE == ROOT/'outputs/claims/B12_full_20261019'
    assert set(state['records']) == set(map(str,B12_IDS))
    assert len(B12_IDS)==len(set(B12_IDS))==50
    for rec in state['records'].values():
        assert rec['status'] != 'REUSED'
        for path in rec['attempts']:
            assert Path(path).resolve().parent == BASE.resolve()

def main():
    raise RuntimeError("Owner-waiver workflow retired: see outputs/claims/B12_B13_semantic_20261019/progress.json")
    lock=(BASE/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read(PROGRESS);validate_state(state);state.update(batch_status='RUNNING',terminal_status=False,queuePID=os.getpid())
    runtime=resolve_runtime(ROOT)
    for id in B12_IDS:
        rec=state['records'][str(id)]
        if rec['status'] in ('REUSED','COMPLETE','PENDING_VISUAL','BLOCKED'):continue
        if rec['status'] in ('RUNNING','VALIDATING'):
            raise RuntimeError(f'Recovery required for ID {id}: inspect owned_processes.json and live process identities before resuming; never duplicate on stale heartbeat')
        state['currentID']=id
        for attempt in range(len(rec['attempts'])+1,4):
            folder=BASE/f'{id}_astra_attempt{attempt:02d}'
            rec.update(status='RUNNING',artifact_path=str(folder));rec['attempts'].append(str(folder));save(state)
            event('ATTEMPT_START',id=id,attempt=attempt)
            command=[sys.executable,str(ROOT/'scripts/components_signing_run.py'),'--clip',str(id),'--out',str(folder),'--positive-control',str(BASE/'positive_attempt01/verification.json'),'--no-action-control',str(BASE/'negative_attempt01/verification.json'),'--owner-waives-semantic-checker']
            try:
                rc=execute(command,BASE/f'{id}_attempt{attempt:02d}.log',state)
                failure=outage(folder)
                if failure:
                    rec.update(status='BLOCKED',reason='Authentication/rate-limit outage: '+failure)
                    state.update(batch_status='AUTH_BLOCKED',terminal_status=True,reason=rec['reason']);save(state);reports(state);return
                assert rc==0, f'Runner exit {rc}; inspect {folder}'
                rec['status']='VALIDATING';save(state)
                rc=execute([sys.executable,str(ROOT/'scripts/audit_signing_inference.py'),'--run',str(folder),'--out',str(folder/'inference_audit.json')],folder/'audit.log',state,120)
                assert rc==0 and read(folder/'inference_audit.json')['status']=='PASS_INFERENCE_AND_ACTION_PROVENANCE','Inference audit failed'
            except Exception as exc:
                rec['reason']=repr(exc);event('ATTEMPT_FAILURE',id=id,attempt=attempt,reason=repr(exc))
                # Retry only proven pre-request startup failures after owned groups ended.
                from components_signing_run import inference_started
                from astra_process import group_exists
                owned=read(folder/'owned_processes.json') if (folder/'owned_processes.json').exists() else {}
                safe=((folder/'startup_failure.json').exists() and not inference_started(folder/'job')
                      and owned and all(not group_exists(owned[k]) for k in ('driver_pid','broker_pid')))
                if not safe or attempt==3:
                    rec['status']='BLOCKED';save(state);break
                save(state);continue
            # Rendering retries always reuse this episode; never spend another inference.
            for render_attempt in range(1,4):
                out=folder/('inspection_replay' if render_attempt==1 else f'inspection_replay_attempt{render_attempt:02d}')
                try:
                    rc=execute(['flock',str(runtime.lock_path),*runtime.command([str(folder/'job/scripts/components_signing_render.py'),'--run',str(folder/'job/evidence'),'--out',str(out)])],folder/f'render{render_attempt:02d}.log',state,450)
                    assert rc==0, f'Render exit {rc}'
                    validate_render(folder,out)
                    rec.update(status='PENDING_VISUAL',render_path=str(out),reason='');event('DIAGNOSTIC_VALIDATED',id=id,artifact_path=str(folder));break
                except Exception as exc:
                    atomic(folder/f'render_failure{render_attempt:02d}.json',dict(reason=repr(exc),utc=utc(),reuse_saved_measurements=True))
                    rec.update(status='BLOCKED',reason='Render failed: '+repr(exc));event('RENDER_FAILURE',id=id,reason=repr(exc))
            save(state);reports(state)
            if id==201 and rec['status']=='PENDING_VISUAL':
                state['batch_status']='FIRST_SAMPLE_REVIEW';save(state)
                while not (BASE/'first_sample_approved.json').exists():
                    save(state);time.sleep(5)
                approval=read(BASE/'first_sample_approved.json')
                assert approval['protocol_sha256']==sha(folder/'protocol.json')
                state['batch_status']='RUNNING';save(state)
            break
    state.update(currentID=None,batch_status='AWAITING_VISUAL_REVIEW' if any(r['status']=='PENDING_VISUAL' for r in state['records'].values()) else 'FINISHED_WITH_FAILURES',terminal_status=False)
    save(state);reports(state)

if __name__=='__main__':
    try:main()
    except BaseException:
        event('SUPERVISOR_EXCEPTION',traceback=traceback.format_exc());raise
