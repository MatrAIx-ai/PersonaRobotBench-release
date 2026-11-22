"""Frozen blinded auxiliary recognition calibration using existing Codex broker transport.
Not a formal semantic PASS checker. No candidate target or policy rationale supplied.
"""
import hashlib,json,os,subprocess,time,uuid
from pathlib import Path
from PIL import Image,ImageDraw
from astra_broker import run
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/claims/B12_B13_semantic_20261019'
LABELS=['sister','hurry','hungry','enjoy_your_meal','brother','tree','heavy','cry','family','wise','OTHER','UNKNOWN']
PROMPT='''You are an auxiliary sign-language recognizer in a BLINDED calibration experiment, not the motor policy. The images contain every decoded frame in temporal order, arranged left-to-right then top-to-bottom across numbered sheets. The language is Turkish Sign Language (TID), NOT ASL. Classify the visible lexical sign from: sister (abla), hurry (acele), hungry (acikmak), enjoy_your_meal (afiyet_olsun), brother (agabey), tree (agac), heavy (agir), cry (aglamak), family (aile), wise (akilli), OTHER, UNKNOWN. No target label is provided. Do not infer meaning from generic gestures, English/ASL associations, filenames, or identity. Consider handshape, orientation, body-relative location, path, repetition/order and nonmanual cues. If TID knowledge, visibility or temporal resolution is inadequate, use UNKNOWN. Confidence is descriptive and cannot establish semantic success. Do not use tools or read files. Return ONLY JSON with exactly these keys: label (one listed English token), confidence (number 0..1), observed_cues (array of strings describing visible evidence), missing_or_uncertain_cues (array of strings).'''
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');os.replace(t,p)
def packets(video,out,mode='normal'):
 out.mkdir(exist_ok=False)
 raw=out/'decoded';raw.mkdir()
 subprocess.run(['ffmpeg','-v','error','-i',str(video),'-vsync','0',str(raw/'%06d.png')],check=True)
 frames=sorted(raw.glob('*.png'));assert frames and len(frames)<500
 order=list(range(len(frames)))
 if mode=='noop':order=[0]*len(frames)
 if mode=='reversed':order=order[::-1]
 images=[]
 for start in range(0,len(order),16):
  sheet=Image.new('RGB',(1024,1088),'white');draw=ImageDraw.Draw(sheet)
  for k,idx in enumerate(order[start:start+16]):
   im=Image.open(frames[idx]).convert('RGB');im.thumbnail((256,256));x=(k%4)*256;y=(k//4)*272
   sheet.paste(im,(x,y+16));draw.text((x+3,y+2),f'Frame {start+k+1}',fill='black')
  p=out/f'sheet{start//16:02d}.jpg';sheet.save(p,quality=93);images.append(p)
 # Decoded sources stay outside the judge working directory and are never model context.
 return images,len(frames)
def main():
 import fcntl
 lock=(BASE/'semantic_inference.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 output=BASE/'auxiliary_judge_v1';output.mkdir(exist_ok=False)
 (output/'frozen_judge.py').write_bytes(Path(__file__).read_bytes())
 atomic(output/'frozen_protocol.json',dict(model='gpt-6-astra',effort='medium',prompt=PROMPT,prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),labels=LABELS,formal_pass_enabled=False,policy='Auxiliary calibration only; no same-model judgment is ground truth',script_sha256=sha(__file__),one_worker=True))
 src=BASE/'sources/autsl_independent_attempt03';rows=[json.loads(l) for l in (src/'inventory.jsonl').read_text().splitlines()]
 cases=[(src/(r['sample_id']+'.mp4'),r['class_id'],'normal',r['sample_id']) for r in rows]
 # Negative temporal controls do not receive a positive semantic class.
 cases += [(src/(rows[k]['sample_id']+'.mp4'),None,'noop',rows[k]['sample_id']) for k in (0,4)]
 for n,(video,label,mode,source_id) in enumerate(cases):
  identity=uuid.uuid4().hex;folder=output/identity;folder.mkdir();images,count=packets(video,folder/'images',mode);work=folder/'judge';work.mkdir()
  command=['codex','exec','--ignore-user-config','--ephemeral','--skip-git-repo-check','-C',str(work),'-m','gpt-6-astra','-c','model_reasoning_effort="medium"','-s','read-only','--json','-o',str(work/'response.json')]
  for image in images:command+=['--image',str(image)]
  command+=['-']
  receipt=dict(request_id=identity,model='gpt-6-astra',reasoning_effort='medium',command=command,prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),images={str(p):sha(p) for p in images},source_video_sha256=sha(video),frames=count,started_unix=time.time())
  atomic(work/'invocation.json',receipt);(work/'prompt.txt').write_text(PROMPT)
  atomic(output/'progress.json',dict(current=n+1,total=len(cases),heartbeat_unix=time.time(),pid=os.getpid(),current_request=identity))
  with (work/'events.jsonl').open('x') as events,(work/'stderr.log').open('x') as err:
   import concurrent.futures
   with concurrent.futures.ThreadPoolExecutor(1) as pool:
    future=pool.submit(run,command,input=PROMPT,stdout=events,stderr=err,timeout=300)
    while not future.done():
     atomic(output/'progress.json',dict(current=n+1,total=len(cases),heartbeat_unix=time.time(),pid=os.getpid(),current_request=identity));time.sleep(5)
    future.result()
  response=json.loads((work/'response.json').read_text())
  assert set(response)=={'label','confidence','observed_cues','missing_or_uncertain_cues'} and response['label'] in LABELS
  assert isinstance(response['confidence'],(int,float)) and 0<=response['confidence']<=1
  wire=[json.loads(l) for l in (work/'events.jsonl').read_text().splitlines() if l.strip()]
  assert any(x.get('type')=='turn.completed' for x in wire)
  assert any(x.get('type')=='item.completed' and x.get('item',{}).get('type')=='agent_message' and json.loads(x['item']['text'])==response for x in wire if x.get('item',{}).get('type')=='agent_message')
  receipt.update(finished_unix=time.time(),response_sha256=sha(work/'response.json'),events_sha256=sha(work/'events.jsonl'));atomic(work/'invocation.json',receipt)
  # Expected labels are kept ONLY in the scorer manifest, never in the judge prompt.
  with (output/'scoring.jsonl').open('a') as f:f.write(json.dumps(dict(request_id=identity,source_id=source_id,expected=LABELS[label] if label is not None else 'UNKNOWN',mode=mode,predicted=response['label'],confidence=response['confidence'],formal_pass=False))+'\n')
 atomic(output/'progress.json',dict(current=None,total=len(cases),completed=len(cases),terminal=True,heartbeat_unix=time.time()))
if __name__=='__main__':main()
