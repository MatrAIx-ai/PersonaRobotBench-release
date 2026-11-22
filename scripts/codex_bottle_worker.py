"""Use a local authenticated Codex CLI through an explicit file exchange.

This transport saves Codex events, not fabricated Responses API receipts.
Only the upstream public RGB/joint/instruction whitelist is sent to Codex.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from persona_bridge.astra import MODEL,atomic_json,load_json
from persona_bridge.astra_manipulation import SYSTEM_PROMPT,prepare_manipulation_input as prepare_skill_input,build_manipulation_schema as build_skill_schema,validate_manipulation_action as validate_skill_action,SKILL_STATUSES
from scripts.astra_manipulation_worker import read_manipulation_sensors as read_skill_sensors

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--exchange-dir',type=Path,required=True)
    parser.add_argument('--timeout',type=float,default=900)
    parser.add_argument('--api-timeout',type=float,default=900)
    parser.add_argument('--base-url')
    parser.add_argument('--api-key-env')
    parser.add_argument('--max-retries',type=int,default=0)
    args=parser.parse_args()
    exchange=args.exchange_dir.resolve()
    history=[]
    index=0
    atomic_json(exchange/'model_summary.json',{'model':MODEL,'transport':'Codex CLI via authenticated local SSH broker',
        'reasoning_effort':'low','structured_outputs':True,'credential_location':'local Codex login; no credentials on simulator',
        'policy_type':'vision_language_pixel_skill_decisions','skills':['pick_bottle','place_bottle','finish']})
    while True:
        request_path=exchange/f'request_{index:03d}.json'
        deadline=time.monotonic()+args.timeout
        while not request_path.exists():
            if (exchange/'stop.json').exists():return 0
            if time.monotonic()>deadline:raise TimeoutError('No simulator request')
            time.sleep(.1)
        request=load_json(request_path.read_bytes())
        response_path=Path(request['response_path']).resolve()
        if response_path.parent!=exchange or response_path.exists():raise ValueError('Invalid response path')
        try:
            previous=request.get('previous_skill_status','issued')
            if previous not in SKILL_STATUSES:raise ValueError('Invalid skill status')
            if history:history[-1]['status']=previous
            joints,stamp,width,height,png=read_skill_sensors(request)
            public=prepare_skill_input(request['instruction'],joints,image_width=width,image_height=height,time_s=stamp,available_skills=request["available_skills"],previous_skills=history)
            folder=exchange/f'inference_{index:03d}'
            folder.mkdir(exist_ok=False)
            (folder/'robot_camera.png').write_bytes(png)
            atomic_json(folder/'public_input.json',public)
            atomic_json(folder/'schema.json',build_skill_schema(width,height,request["available_skills"]))
            (folder/'prompt.txt').write_text('You are acting only as a visual robot policy. Do not use tools, inspect files, or access the network. '
                'Choose one action using only the attached camera image and the measured observation below. '
                'Return exactly the JSON action required by the output schema.\n\n'+SYSTEM_PROMPT+'\n\n'+json.dumps(public,ensure_ascii=False),encoding='utf-8')
            atomic_json(folder/'codex_job.json',{'request_id':request['request_id'],'model':MODEL,'index':index,
                'image_sha256':hashlib.sha256(png).hexdigest(),'created_unix':time.time(),'status':'ready'})
            print('Codex request',index,flush=True)
            start=time.monotonic()
            answer=folder/'codex_result.json'
            deadline=time.monotonic()+args.api_timeout
            while not answer.exists():
                if (exchange/'stop.json').exists():return 0
                if time.monotonic()>deadline:raise TimeoutError('Local Codex broker did not return')
                time.sleep(.1)
            result=load_json(answer.read_bytes())
            if result.get('request_id')!=request['request_id'] or result.get('status')!='ok':
                raise RuntimeError('Codex broker failed: '+str(result.get('error','invalid result')))
            action=validate_skill_action(result['action'],width,height,request['available_skills'])
            response={'schema_version':'1.0','status':'ok','model':MODEL,'transport':'Codex CLI',
                'request_id':request['request_id'],'request_index':index,'simulation_time_s':stamp,
                'action':action,'latency_s':time.monotonic()-start,'usage':result.get('usage'),
                'codex_thread_id':result.get('thread_id'),'image_sha256':hashlib.sha256(png).hexdigest(),
                'evidence_dir':str(folder),'note':'CLI transcript is retained; no Responses API response is claimed.'}
            atomic_json(response_path,response)
            history.append({**action,'status':'issued'});history=history[-3:]
            index+=1
        except Exception as exc:
            atomic_json(response_path,{'schema_version':'1.0','status':'error','request_id':request['request_id'],
                                      'model':MODEL,'error_type':type(exc).__name__,'error':str(exc)})
            raise

if __name__=='__main__':
    raise SystemExit(main())
