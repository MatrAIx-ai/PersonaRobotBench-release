"""Actual control-video review sheets; never marks pictures viewed."""
import argparse,json,hashlib,subprocess,io,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--expected',type=Path,required=True);a=p.parse_args();b=a.base;expected=json.loads(a.expected.read_text());reuse=json.loads((b/'control_evidence/reuse_manifest.json').read_text());rows=[];pending=[]
 for name,goal in expected.items():
  if name not in reuse['sources']:pending.append(name);continue
  run=b/'control_evidence'/f'{name}_attempt01';result=json.loads((run/'semantic_result/result.json').read_text());trace=json.loads((run/'trace.json').read_text());v=json.loads((run/'verification.json').read_text());series=json.loads((run/'semantic_result/timeseries.json').read_text());n=len(trace);video=run/'replay.mp4';count=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','default=nw=1:nk=1',str(video)]));assert n==count==len(series)
  assert result['trace_sha256']==sha(run/'trace.json') and result['verification_sha256']==sha(run/'verification.json') and v['status']=='EXECUTED'
  ready=result.get('metrics',{}).get('ready_s');start=min(range(n),key=lambda i:abs(trace[i]['t']-ready)) if ready is not None else n//2
  key='wise_index_tip_body' if 'wise_index_tip_body' in series[-1]['hands']['right'] else 'palm_body';heights=[f['hands']['right'][key][2] for f in series];region=range(start,n);high=max(region,key=lambda i:heights[i]);low=min(region,key=lambda i:heights[i]);indexes=[start,high,low,n-1];rows.append(dict(name=name,expected=goal,actual=result['authored_task_success'],run=str(run),frames=n,sampled_frames=indexes,video_sha256=sha(video),trace_sha256=sha(run/'trace.json'),verification_sha256=sha(run/'verification.json'),result_sha256=sha(run/'semantic_result/result.json'),failed_terms=[k for k,v in result['terms'].items() if not v]))
 manifest=dict(viewed=False,scope='Actual recorded frames and numerical gate provenance only; all sheets still require real human/model image inspection',pending=pending,cases=rows,images={})
 for page in range(math.ceil(len(rows)/4)):
  group=rows[page*4:page*4+4];sheet=Image.new('RGB',(1280,len(group)*265),'white');draw=ImageDraw.Draw(sheet)
  for row,c in enumerate(group):
   draw.text((5,row*265+4),f"{c['name']} expected {c['expected']} / actual {c['actual']}; actual frames {c['sampled_frames']}",fill='black')
   for col,i in enumerate(c['sampled_frames']):
    data=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(Path(c['run'])/'replay.mp4'),'-vf',f'select=eq(n\\,{i})','-frames:v','1','-f','image2pipe','-vcodec','png','-threads','1','-']);im=Image.open(io.BytesIO(data));im.thumbnail((320,240));sheet.paste(im,(320*col,row*265+25))
  out=b/f'control_sheet_{page+1:02d}.png';sheet.save(out);manifest['images'][str(out)]=sha(out)
 (b/'control_sheets_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(dict(cases=len(rows),pending=pending,pages=len(manifest['images']))))
if __name__=='__main__':main()
