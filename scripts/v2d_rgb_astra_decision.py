"""One real Astra Medium RGB/proprioception decision via authenticated Codex CLI.

This only produces an action. A simulator must validate/apply it and measure
the result. Successful inference alone is never a completed task episode.
Run in a fresh directory containing only public sensor data, not task assets,
goals, private criteria or source trajectories. No scripted action fallback.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from persona_bridge.astra import (MODEL, atomic_json, load_json,
    prepare_public_input, build_request_body, validate_action)


class ModelProtocolError(ValueError):
    """A completed model turn violated its sensor-only action protocol."""


def infer(request_path, image_path, output, *, codex='codex', timeout_s=300):
    output=Path(output).resolve()
    if any((parent/'.git').exists() for parent in output.parents):
        raise ValueError('Model working directory must be outside research Git worktrees')
    output.mkdir(parents=True,exist_ok=False)
    raw=Path(request_path).read_bytes(); request=load_json(raw)
    required={'instruction','robot_state','metadata','time_s','base_mode','decision_horizon_s'}
    if not required.issubset(request) or set(request)-required-{'base_controller','previous_actions'}:
        raise ValueError('Decision request must contain exactly public sensor contract fields')
    public=prepare_public_input(**request)
    image=Path(image_path).read_bytes()
    body=build_request_body(public,image,reasoning_effort='medium')
    # Isolate the model's working directory from our private research checkout.
    # This is an interface boundary, not an OS filesystem security sandbox.
    camera=output/'robot_camera.png'; camera.write_bytes(image)
    schema=output/'action_schema.json'; atomic_json(schema,body['text']['format']['schema'])
    prompt=(body['input'][0]['content'][0]['text']+
        '\nUse only the attached image and following public sensor JSON. '
        'Do not use tools, read other files or inspect the machine. '
        'Return only the requested joint-action JSON. No task outcome is given.\n'+
        json.dumps(public,ensure_ascii=False,allow_nan=False))
    (output/'prompt.txt').write_text(prompt,encoding='utf-8')
    atomic_json(output/'public_input.json',public)
    response=output/'action.json'
    command=[codex,'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check',
             '-C',str(output),'-m',MODEL,'-c','model_reasoning_effort="medium"',
             '-c','project_doc_max_bytes=0',
             '-s','read-only','--json','--image',str(camera),'--output-schema',str(schema),
             '-o',str(response),'-']
    sha=lambda data:hashlib.sha256(data).hexdigest()
    receipt={'status':'STARTED','model':MODEL,'reasoning_effort':'medium','command':command,
             'input_sha256':sha(raw),'public_input_sha256':sha((output/'public_input.json').read_bytes()),
             'prompt_sha256':sha(prompt.encode()),'image_sha256':sha(image),
             'started_unix':time.time(),'source_motion_used_as_controller':False,
             'executed_actions':0,'completed_task_episode':False}
    receipt.update(cli_invocations=1,model_turn_started=False,completed_model_turns=0)
    receipt['project_instructions_disabled']=True
    receipt['filesystem_boundary']='Clean work directory and no project docs; not an OS filesystem isolation claim'
    atomic_json(output/'invocation.json',receipt)
    try:
        with (output/'events.jsonl').open('w',encoding='utf-8') as stdout, (output/'stderr.log').open('w',encoding='utf-8') as stderr:
            result=subprocess.run(command,input=prompt,text=True,encoding='utf-8',
                                  stdout=stdout,stderr=stderr,timeout=timeout_s,check=False)
        receipt['returncode']=result.returncode
        events=[load_json(line) for line in (output/'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        receipt['model_turn_started']=any(e.get('type')=='turn.started' for e in events)
        receipt['completed_model_turns']=int(any(e.get('type')=='turn.completed' for e in events))
        if result.returncode:
            raise RuntimeError('Model invocation failed; see retained stderr and events')
        if not any(e.get('type')=='turn.completed' for e in events):
            raise RuntimeError('Missing completed model turn')
        for event in events:
            item=event.get('item',{})
            if event.get('type','').startswith('item.') and item.get('type') not in ('agent_message','reasoning'):
                if item.get('type')=='error':raise RuntimeError('CLI emitted an error item; inspect retained events')
                raise ModelProtocolError('Unexpected tool/event item; action is not admissible as a sensor-only decision')
        try:action=validate_action(load_json(response.read_bytes()),public['controlled_joint_names'])
        except ValueError as error:raise ModelProtocolError(str(error)) from error
        receipt.update(status='INFERENCE_COMPLETE_NOT_EXECUTED',
                       response_sha256=sha(response.read_bytes()),completed_unix=time.time())
        atomic_json(output/'validated_action.json',action)
        atomic_json(output/'invocation.json',receipt)
        return action
    except BaseException as error:
        receipt.update(status='MODEL_PROTOCOL_FAILURE_NOT_EXECUTED' if isinstance(error,ModelProtocolError) else 'INFERENCE_ERROR_NOT_EXECUTED',error_type=type(error).__name__,
                       error=str(error),completed_unix=time.time())
        atomic_json(output/'invocation.json',receipt)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('request','image','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--codex',default='codex');p.add_argument('--timeout-s',type=float,default=300)
    a=p.parse_args();infer(a.request,a.image,a.output,codex=a.codex,timeout_s=a.timeout_s)
