"""Legacy strict-form v1 comparison: two fresh Astra Medium visual reviews.

This preserves the historical blind/strict-YES experiment. The current
robot-tolerant v2 subagent workflow is documented in
docs/wlasl_sign_adapter_handoff.md; this script does not select that rubric.

This is a VLM-only assessment, never a human-validated semantic success checker.
No simulator, source-persona or policy result is supplied to either judge.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def obj(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


def strings():return {'type':'array','items':{'type':'string'}}


def response_schema(targeted):
    fields={
        'scope':{'type':'string','enum':['VLM_ONLY_VISUAL_ASSESSMENT']},
        'interpretation':{'type':'string'},
        'confidence':{'type':'string','enum':['low','medium','high']},
        'observations':{'type':'array','items':obj({
            'feature':{'type':'string'},
            'assessment':{'type':'string','enum':['supported','contradicted','not_observable']},
            'frame_indices':{'type':'array','items':{'type':'integer','minimum':0,'maximum':23}},
            'evidence':{'type':'string'}})},
        'alternative_interpretations':strings(),'limitations':strings(),
        'rationale':{'type':'string'}}
    if targeted:fields['verdict']={'type':'string','enum':['PASS','FAIL','UNCERTAIN']}
    else:fields['recognition_status']={'type':'string','enum':['RECOGNIZED','AMBIGUOUS','UNRECOGNIZABLE','INSUFFICIENT_VISUAL_EVIDENCE']}
    return obj(fields)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--codex',default=shutil.which('codex') or 'codex')
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    render=a.render.resolve();m=json.loads((render/'render_manifest.json').read_text())
    if m.get('overlay_enabled') is not False or len(m['frames'])!=24:raise ValueError('Require24 freshly rendered frames with overlay explicitly disabled')
    input_frames=[]
    for i,r in enumerate(m['frames']):
        file=render/r['path']
        if file.parent!=render or file.is_symlink() or file.suffix!='.png':raise ValueError('Unexpected frame input')
        input_frames.append({'index':i,'path':str(file),'time_s':r['t'],'sha256':sha(file)})
    protocol={'model':'gpt-6-astra','reasoning_effort':'medium','phases':['blind','targeted'],
              'source_render_manifest_sha256':sha(render/'render_manifest.json'),'frames':input_frames,
              'scope':'VLM-only same-model-family visual screening, not independent human ASL validation',
              'target_hidden_in_blind_phase':True,'prior_phase_output_hidden_in_targeted_phase':True,
              'supplied_inputs':'24 neutral PNGs + chronological times + phase prompt only',
              'no_policy_code_or_outcome_supplied':True,'no_negative_controls_evaluated':True,
              'human_semantic_success':'N/A','source_persona_success':'N/A'}
    dump(a.out/'protocol.json',protocol)
    # Neither the neutral input folder nor argv handed to Codex identifies the
    # source dataset, clip, target (phase1), policy, previous results or metadata.
    with tempfile.TemporaryDirectory(prefix='gesture-review-') as temp:
        neutral=Path(temp);frames=neutral/'images';frames.mkdir()
        images=[]
        for item in input_frames:
            dest=frames/f"{item['index']:02d}.png";shutil.copyfile(item['path'],dest);images.append(dest)
        timeline=[{'frame_index':x['index'],'seconds_from_first_frame':round(x['time_s']-input_frames[0]['time_s'],4)} for x in input_frames]
        common=('You are visually assessing a robot-hand gesture from24 attached images in chronological order. '
                'Use only the attached images and the timing below. Do not call tools, read files, browse, inspect the environment, or use hidden metadata. '
                'The input is sampled still images, not a video. Distinguish directly visible observations from assumptions. '
                'Do not invent unseen fingers, contact, body location, force, joint angle values, or face signals. '
                'Any motion claim needs evidence from multiple chronological frame indices. '
                'Confidence is qualitative, not a calibrated probability. Give uncertainty where framing, occlusion or temporal sampling limits inference. '
                'Return only JSON matching the supplied schema. Do not certify human ASL validation or personal style.\n'
                'FRAME TIMELINE:\n'+json.dumps(timeline)+'\n')
        for phase in ('blind','targeted'):
            folder=neutral/phase;folder.mkdir()
            schema=response_schema(phase=='targeted');dump(folder/'schema.json',schema)
            if phase=='blind':
                prompt=common+('Identify what, if any, isolated American Sign Language lexical sign is visibly produced. '
                    'There is no promised target sign and no guarantee the movement is linguistic or correct. '
                    'Give an open-ended interpretation or unknown; alternatives may include nonlinguistic hand exercise. '
                    'Do not force recognition. Distinguish preparatory finger changes from a coherent sign.\n')
            else:
                prompt=common+('The intended isolated ASL sign is YES. An independent teaching definition describes an S hand (a closed fist with thumb across the front of the curled fingers) '
                    'and an up/down nod-like flexion/extension at the wrist. Definition provenance: ASL University, William Vicars, YES entry; no browsing needed. '
                    'Judge whether the visible realization supports that intended sign. Allow legitimate signing variation; do not demand exact replication of a particular source video. '
                    'Assess handshape/thumb placement, palm orientation, wrist motion relative to visible wrist/base, location/framing, and clarity of the sign. '
                    'Do not invent required repetition count or facial cues from this short definition. '
                    'Verdict rules frozen before viewing: PASS only when necessary visible features are supported without an unresolved meaning-changing contradiction; '
                    'FAIL only for a clearly visible contradiction of a necessary feature; UNCERTAIN when necessary evidence is missing or ambiguous. '
                    'This verdict is only VLM visual screening, not ground truth. Do not treat intended label as proof of correctness.\n')
            prompt+='RESPONSE SCHEMA:\n'+json.dumps(schema)
            (folder/'prompt.txt').write_text(prompt)
            cmd=[a.codex,'exec','--ignore-user-config','--ephemeral','--skip-git-repo-check','-C',str(folder),
                 '-m','gpt-6-astra','-c','model_reasoning_effort="medium"','-s','read-only','--json',
                 '--output-schema',str(folder/'schema.json'),'-o',str(folder/'response.json')]
            for image in images:cmd+=['--image',str(image)]
            cmd+=['--','-']
            receipt={'phase':phase,'model':'gpt-6-astra','reasoning_effort':'medium','command':cmd,
                     'started_unix':time.time(),'prompt_sha256':sha(folder/'prompt.txt'),
                     'image_sha256':[sha(x) for x in images],'status':'RUNNING'}
            try:
                with (folder/'events.jsonl').open('x') as events,(folder/'stderr.log').open('x') as errors:
                    completed=subprocess.run(cmd,input=prompt,text=True,stdout=events,stderr=errors,timeout=300)
                receipt['exit_code']=completed.returncode
                if completed.returncode:raise RuntimeError('Codex visual review failed; see preserved stderr')
                wire=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines() if x.strip()]
                if not any(e.get('type')=='turn.completed' for e in wire):raise ValueError('No completed inference')
                items=[e['item'] for e in wire if e.get('type')=='item.completed']
                forbidden=[x.get('type') for x in items if x.get('type') not in ('agent_message','reasoning')]
                if forbidden:raise ValueError('Judge used tools; blinding invalid: '+str(forbidden))
                response=json.loads((folder/'response.json').read_text())
                if set(response)!=set(schema['required']):raise ValueError('Response fields differ from schema')
                messages=[x['text'] for x in items if x.get('type')=='agent_message']
                if not any(json.loads(x)==response for x in messages):raise ValueError('Response differs from actual model stream')
                receipt.update(status='PASS_INFERENCE_PROVENANCE_NOT_SEMANTIC_SUCCESS',finished_unix=time.time(),
                               response_sha256=sha(folder/'response.json'),no_tool_calls=True,
                               usage=[e.get('usage') for e in wire if e.get('type')=='turn.completed'])
            except BaseException as exc:
                receipt.update(status='FAILED_OR_INVALID',error=repr(exc),finished_unix=time.time())
                raise
            finally:
                dump(folder/'invocation.json',receipt)
                shutil.copytree(folder,a.out/phase)
                if not (a.out/'inputs').exists():shutil.copytree(frames,a.out/'inputs')
            print(json.dumps({'phase':phase,'inference_status':receipt['status'],
                              'recognition_status':response.get('recognition_status'),'verdict':response.get('verdict')}),flush=True)
    print(json.dumps({'out':str(a.out),'human_semantic_success':'N/A','source_persona_success':'N/A'}))


if __name__=='__main__':main()
