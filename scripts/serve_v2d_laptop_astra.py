"""Relay one episode's public sensor packets to real local Astra Medium calls.

Simulation remains on CS01. Only named public JSON/PNG packets are downloaded;
credentials, private task states and source trajectories are never transferred
by this relay. A completed saved call is republished without another inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
import uuid

try:
    from .v2d_rgb_astra_decision import infer,ModelProtocolError
    from .v2d_relay_transport import run_transport,atomic_finalize_code,RelayTransportUnavailable
except ImportError:
    from v2d_rgb_astra_decision import infer,ModelProtocolError
    from v2d_relay_transport import run_transport,atomic_finalize_code,RelayTransportUnavailable
from persona_bridge.astra import atomic_json


def ssh(host,command,missing_ok=False):
    result=run_transport(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',host,command],timeout=25)
    if result.returncode and not (missing_ok and result.returncode==1):
        raise RuntimeError('SSH transport failed: '+str(result.returncode))
    return result


def scp(source,target):
    run_transport(['scp','-o','BatchMode=yes','-o','ConnectTimeout=12',source,target],timeout=30).check_returncode()


def publish_atomic(host,local_file,remote_file):
    temporary=remote_file+'.partial-'+uuid.uuid4().hex
    scp(str(local_file),host+':'+temporary)
    digest=hashlib.sha256(Path(local_file).read_bytes()).hexdigest()
    ssh(host,'python3 -c '+shlex.quote(atomic_finalize_code(temporary,remote_file,digest)))


def validate_retained_call(output,packet):
    receipt=json.loads((output/'invocation.json').read_text(encoding='utf-8'))
    if (receipt.get('input_sha256')!=hashlib.sha256((packet/'request.json').read_bytes()).hexdigest()
        or receipt.get('image_sha256')!=hashlib.sha256((packet/'observation.png').read_bytes()).hexdigest()):
        raise RuntimeError('Retained call belongs to different sensor inputs')
    if receipt.get('status')=='MODEL_PROTOCOL_FAILURE_NOT_EXECUTED':
        raise ModelProtocolError('Retained completed model protocol failure; no new inference')
    if (receipt.get('status')!='INFERENCE_COMPLETE_NOT_EXECUTED'
        or receipt.get('response_sha256')!=hashlib.sha256((output/'action.json').read_bytes()).hexdigest()):
        raise RuntimeError('Retained incomplete or mismatched call; inspect before any fresh inference')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',required=True);p.add_argument('--remote-root',required=True)
    p.add_argument('--local-root',type=Path,required=True);p.add_argument('--max-decisions',type=int,default=6)
    p.add_argument('--codex',default='codex');a=p.parse_args()
    local=a.local_root.resolve();local.mkdir(parents=True,exist_ok=True)
    if any((parent/'.git').exists() for parent in (local,*local.parents)):
        p.error('Use a clean local directory outside research worktrees')
    status={'status':'WAITING','model':'gpt-6-astra','reasoning_effort':'medium','completed_calls':0}
    import os
    status['owner_pid']=os.getpid()
    save=lambda:atomic_json(local/'worker_status.json',status)
    save()
    for index in range(a.max_decisions):
        remote=a.remote_root.rstrip('/')+f'/policy_exchange/{index:03d}'
        deadline=time.monotonic()+900;transfer_failures=0
        while True:
            try:
                # Old ready packets remain archived. Never republish them into
                # an episode that became terminal during a disconnected relay.
                episode=ssh(a.host,'cat '+shlex.quote(a.remote_root.rstrip('/')+'/episode.json'),missing_ok=True)
                if episode.returncode==0:
                    state=json.loads(episode.stdout).get('status')
                    if state in ('ENGINEERING_ERROR','MODEL_ACTION_REJECTED','MEASURED_POLICY_EPISODE'):
                        status.update(status='EPISODE_TERMINAL',episode_status=state);save();return 0
                ready=ssh(a.host,'test -f '+shlex.quote(remote+'/ready.json'),missing_ok=True)
                if ready.returncode==0:break
                transfer_failures=0
            except (RuntimeError,subprocess.TimeoutExpired):
                transfer_failures+=1
                status.update(status='TRANSPORT_WAIT',consecutive_transport_failures=transfer_failures);save()
                if transfer_failures>=3:raise
            if time.monotonic()>deadline:raise TimeoutError('No next public request; do not restart simulator blindly')
            time.sleep(2)
        packet=local/f'packet_{index:03d}';packet.mkdir(exist_ok=True)
        try:
            scp(a.host+':'+remote+'/request.json',str(packet/'request.json'))
            scp(a.host+':'+remote+'/observation.png',str(packet/'observation.png'))
        except RelayTransportUnavailable:
            status.update(status='TRANSPORT_UNAVAILABLE',request_index=index);save();raise
        output=local/f'inference_{index:03d}';receipt_path=output/'invocation.json'
        try:
            if output.exists():
                validate_retained_call(output,packet)
            else:
                status.update(status='INFERENCING',request_index=index);save()
                infer(packet/'request.json',packet/'observation.png',output,codex=a.codex,timeout_s=300)
            # Receipt first, complete action last; engine waits for both.
            publish_atomic(a.host,receipt_path,remote+'/invocation.json')
            publish_atomic(a.host,output/'action.json',remote+'/action.json')
            status.update(status='PUBLISHED',completed_calls=index+1);save()
        except BaseException as error:
            completed=json.loads(receipt_path.read_text(encoding='utf-8')).get('completed_model_turns',0) if receipt_path.exists() else 0
            atomic_json(packet/'error.json',{'status':'BROKER_ERROR','error_type':type(error).__name__,'error':str(error),
                'failure_kind':'MODEL_PROTOCOL' if isinstance(error,ModelProtocolError) else 'INFRASTRUCTURE',
                'completed_model_turns':completed})
            status.update(status='TRANSPORT_UNAVAILABLE' if isinstance(error,RelayTransportUnavailable) else 'BROKER_ERROR',
                error_type=type(error).__name__);save()
            if not isinstance(error,RelayTransportUnavailable):
                try:publish_atomic(a.host,packet/'error.json',remote+'/error.json')
                except RelayTransportUnavailable:
                    status['error_publication_transport_unavailable']=True;save()
            raise
    status.update(status='DECISION_BUDGET_PUBLISHED');save();return 0


if __name__=='__main__':raise SystemExit(main())
