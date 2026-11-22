"""Bridge simulator sensor requests to the user's local authenticated Codex CLI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import paramiko

def connect(args):
    client=paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=os.environ.get(args.password_env) if args.password_env else None
    client.connect(args.host,port=args.port,username=args.user,password=password,timeout=20,
                   look_for_keys=True,allow_agent=True)
    return client

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--exchange',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout',type=int,default=1800)
    parser.add_argument('--host',required=True)
    parser.add_argument('--port',type=int,default=22)
    parser.add_argument('--user',required=True)
    parser.add_argument('--repo',type=Path,required=True,help='Local checkout containing the selected task interface')
    parser.add_argument('--password-env',help='Optional SSH password environment variable; prefer SSH keys')
    parser.add_argument('--codex-js',type=Path,help='Path to npm @openai/codex/bin/codex.js')
    parser.add_argument('--interface', choices=('bottle','timed','press','transfer','plan'), required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from importlib import import_module
    module_name={'bottle':'persona_bridge.astra_manipulation','timed':'scripts.timed_visual_skills',
                 'press':'scripts.press_cycle_skills','transfer':'scripts.transfer_visual_skills',
                 'plan':'scripts.interaction_plan_skills'}[args.interface]
    module=import_module(module_name)
    validate_skill_action=getattr(module,'validate_manipulation_action' if args.interface=='bottle' else 'validate_skill_action')
    if not args.exchange.startswith('/') or '..' in args.exchange.split('/'):
        raise ValueError('Unexpected remote exchange path')
    args.output.mkdir(parents=True,exist_ok=True)
    node=shutil.which('node')
    cli=args.codex_js or Path(os.environ.get('APPDATA',''))/'npm/node_modules/@openai/codex/bin/codex.js'
    if not node or not cli.is_file():raise RuntimeError('Codex CLI not found')
    client=connect(args)
    sftp=client.open_sftp()
    started=time.monotonic()
    try:
        for index in range(64):
            remote=args.exchange+f'/inference_{index:03d}'
            while True:
                try:
                    with sftp.open(remote+'/codex_job.json') as f:job=json.load(f)
                    break
                except FileNotFoundError:pass
                try:
                    sftp.stat(args.exchange+'/stop.json')
                    print('Simulator stopped',flush=True)
                    return
                except FileNotFoundError:pass
                if time.monotonic()-started>args.timeout:raise TimeoutError('Simulator request timeout')
                time.sleep(2)
            if job['model']!='gpt-6-astra' or job['index']!=index:raise ValueError('Unexpected model job')
            local=args.output/f'inference_{index:03d}'
            local.mkdir(exist_ok=False)
            for name in ['codex_job.json','public_input.json','schema.json','prompt.txt','robot_camera.png']:
                sftp.get(remote+'/'+name,str(local/name))
            if hashlib.sha256((local/'robot_camera.png').read_bytes()).hexdigest()!=job['image_sha256']:
                raise ValueError('Image digest mismatch')
            cmd=[node,str(cli),'exec','-m','gpt-6-astra','-c','model_reasoning_effort="low"',
                 '--sandbox','read-only','--skip-git-repo-check','--ephemeral','--ignore-user-config',
                 '--json','--output-schema',str((local/'schema.json').resolve()),
                 '-o',str((local/'action.json').resolve()),'-i',str((local/'robot_camera.png').resolve()),
                 '-C',str(local.resolve()),'-']
            invocation={'model':'gpt-6-astra','transport':'local Codex CLI','reasoning_effort':'low',
                        'started_unix':time.time(),'image_sha256':job['image_sha256'],
                        'request_id':job['request_id'],'argv':cmd}
            print('Calling Astra for visual action',index,flush=True)
            result={'request_id':job['request_id'],'status':'error'}
            try:
                for attempt in range(2):
                    attempt_events=local/f'events_attempt_{attempt}.jsonl'
                    attempt_err=local/f'stderr_attempt_{attempt}.log'
                    with attempt_events.open('w',encoding='utf-8') as events, attempt_err.open('w',encoding='utf-8') as err:
                        process=subprocess.run(cmd,input=(local/'prompt.txt').read_text(encoding='utf-8'),
                            text=True,encoding='utf-8',stdout=events,stderr=err,timeout=360,cwd=local)
                    shutil.copy2(attempt_events,local/'events.jsonl')
                    shutil.copy2(attempt_err,local/'stderr.log')
                    if attempt==0 and process.returncode and '429 Too Many Requests' in attempt_events.read_text(encoding='utf-8'):
                        print('Astra returned 429; retrying once after 30 seconds',flush=True)
                        time.sleep(30)
                        continue
                    break
                invocation['returncode']=process.returncode
                if process.returncode:raise RuntimeError('Codex CLI returned '+str(process.returncode))
                events=[json.loads(line) for line in (local/'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
                allowed={'reasoning','agent_message'}
                for event in events:
                    item=event.get('item')
                    if item and item.get('type') not in allowed:
                        raise RuntimeError('Policy used a tool or unsupported event: '+str(item.get('type')))
                completed=[e for e in events if e.get('type')=='turn.completed']
                if not completed:raise RuntimeError('No completed model turn')
                from PIL import Image
                with Image.open(local/'robot_camera.png') as img:width,height=img.size
                action=validate_skill_action(json.loads((local/'action.json').read_text(encoding='utf-8')),width,height)
                result.update(status='ok',action=action,usage=completed[-1].get('usage'),
                    thread_id=next((e.get('thread_id') for e in events if e.get('type')=='thread.started'),None))
                print('Astra action',json.dumps(action),flush=True)
            except Exception as exc:
                result['error']=type(exc).__name__+': '+str(exc)
                print(result['error'],flush=True)
            invocation['finished_unix']=time.time()
            (local/'invocation.json').write_text(json.dumps(invocation,indent=2),encoding='utf-8')
            (local/'codex_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            for name in ['events.jsonl','stderr.log','action.json','invocation.json']:
                if (local/name).exists():sftp.put(str(local/name),remote+'/'+name)
            for path in sorted(local.glob('*_attempt_*')):
                sftp.put(str(path),remote+'/'+path.name)
            sftp.put(str(local/'codex_result.json'),remote+'/codex_result.json.tmp')
            sftp.rename(remote+'/codex_result.json.tmp',remote+'/codex_result.json')
            if result['status']!='ok':return
    finally:
        sftp.close();client.close()

if __name__=='__main__':main()
