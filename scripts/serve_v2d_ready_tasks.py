"""Serve actual waiting policy jobs in lock-acquisition order, never restart them.

Only job status/PID fields and the existing public image/JSON relay cross SSH.
Queued jobs may wait indefinitely while their verified handles remain live;
they do not consume a broker's per-request timeout before obtaining physics.
"""
import argparse
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
try:
    from .collect_v2d_policy_episode import collect
    from .v2d_relay_transport import run_transport,RelayTransportUnavailable
except ImportError:
    from collect_v2d_policy_episode import collect
    from v2d_relay_transport import run_transport,RelayTransportUnavailable


def inspect_relay_job(path,number,proc_root='/proc',owner_uid=None):
    """A missing startup manifest is a wait only with a live exact owner."""
    import json,os
    from pathlib import Path
    path=Path(path);processes=Path(proc_root);output=str(path.parent);uid=os.getuid() if owner_uid is None else owner_uid
    def live(pid):
        p=processes/str(pid)
        try:
            return (p.stat().st_uid==uid
                and p.joinpath('stat').read_text().split(') ',1)[1].split()[0]!='Z'
                and output.encode() in p.joinpath('cmdline').read_bytes().split(bytes([0])))
        except (FileNotFoundError,PermissionError):return False
    if path.exists():
        value=json.loads(path.read_text())
        if value['id']!=number:raise ValueError('Job metadata belongs to another ID')
        pid=value['owner_pid']
        return {'id':number,'status':value['status'],'pid':pid,'live':live(pid)}
    owners=[int(p.name) for p in processes.iterdir() if p.name.isdigit() and live(int(p.name))]
    if len(owners)>1:raise ValueError('Ambiguous live owners for one output')
    return {'id':number,'status':'PREPARING_METADATA' if owners else 'MISSING_METADATA_AND_OWNER',
        'pid':owners[0] if owners else None,'live':bool(owners)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',required=True);p.add_argument('--remote-project',required=True)
    p.add_argument('--attempt',required=True);p.add_argument('--ids',nargs='+',type=int,required=True)
    p.add_argument('--local-root',type=Path,required=True);p.add_argument('--codex',required=True)
    p.add_argument('--remote-artifacts-root',help='Optional private server scratch root containing clip_ID/attempt')
    p.add_argument('--collect-to',type=Path,help='Persist every completed sealed episode under this local clip_ID/attempt root')
    p.add_argument('--max-decisions',type=int,default=12);a=p.parse_args()
    if '/' in a.attempt or '\\' in a.attempt or len(set(a.ids))!=len(a.ids):p.error('Unique IDs and one attempt directory name required')
    local=a.local_root.resolve();local.mkdir(parents=True,exist_ok=False)
    pending=set(a.ids);completed=[];state={'status':'DISPATCHING','pending_ids':sorted(pending),'completed_relays':completed}
    save=lambda:(local/'dispatcher.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    while pending:
        # Deliberately select only lifecycle/handle fields, not private scores.
        code=inspect.getsource(inspect_relay_job)+"\nimport json;from pathlib import Path;r=[]\n"
        artifacts=a.remote_artifacts_root or a.remote_project.rstrip('/')+'/outputs/v2d_tasks'
        code+=f"base=Path({artifacts!r})\n"
        code+=f"for i in {sorted(pending)!r}:\n"
        code+=f" p=base/('clip_'+str(i))/{a.attempt!r}/'episode.json'\n"
        code+=" r.append(inspect_relay_job(p,i))\nprint(json.dumps(r))"
        try:
            result=run_transport(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',a.host,
                '/usr/bin/python3 -c '+shlex.quote(code)],timeout=25)
        except RelayTransportUnavailable:
            state['status']='TRANSPORT_UNAVAILABLE_EXISTING_JOBS_NOT_RESTARTED';save();raise
        result.check_returncode()
        jobs=json.loads(result.stdout);state['last_verified_jobs']=jobs;save()
        failures=[j for j in jobs if j['status']=='ENGINEERING_ERROR' or (not j['live'] and j['status'] not in ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED'))]
        if failures:
            state.update(status='ENGINEERING_STOP',failures=failures);save();return 1
        ready=next((j for j in jobs if j['status']=='WAITING_FOR_ASTRA' and j['live']),None)
        if ready is None:
            terminal=[j for j in jobs if j['status'] in ('MEASURED_POLICY_EPISODE','MODEL_ACTION_REJECTED')]
            for j in terminal:
                entry={'id':j['id'],'status':'ALREADY_TERMINAL_NO_REINFERENCE'}
                if a.collect_to:entry['collection']=collect(a.host,artifacts.rstrip('/')+f"/clip_{j['id']}/"+a.attempt,a.collect_to/f"clip_{j['id']}"/a.attempt)
                pending.remove(j['id']);completed.append(entry)
            state['pending_ids']=sorted(pending);save()
            if pending:time.sleep(2)
            continue
        i=ready['id'];remote=artifacts.rstrip('/')+f'/clip_{i}/'+a.attempt
        state.update(status='SERVING',active_id=i);save()
        command=[sys.executable,str(Path(__file__).with_name('serve_v2d_laptop_astra.py')),
            '--host',a.host,'--remote-root',remote,'--local-root',str(local/f'clip_{i}'),
            '--max-decisions',str(a.max_decisions),'--codex',a.codex]
        result=subprocess.run(command)
        worker=json.loads((local/f'clip_{i}/worker_status.json').read_text(encoding='utf-8'))
        if result.returncode:
            errors=list((local/f'clip_{i}').glob('packet_*/error.json'))
            kind=json.loads(errors[-1].read_text(encoding='utf-8')).get('failure_kind') if errors else None
            if kind!='MODEL_PROTOCOL':state.update(status='RELAY_INFRASTRUCTURE_STOP',worker=worker);save();return 1
        entry={'id':i,'worker':worker,'returncode':result.returncode}
        if a.collect_to:
            state.update(status='COLLECTING_SEALED_EPISODE',active_id=i);save()
            entry['collection']=collect(a.host,remote,a.collect_to/f'clip_{i}'/a.attempt)
        completed.append(entry);pending.remove(i)
        state.update(status='DISPATCHING',pending_ids=sorted(pending));save()
        print('Public relay finished',i,flush=True)
    state['status']='RELAYS_FINISHED_NOT_TASK_ACCEPTANCE';save();return 0


if __name__=='__main__':raise SystemExit(main())
