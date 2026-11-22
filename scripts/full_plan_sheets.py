"""Extract labeled actual video samples; does not assert that anyone reviewed them."""
import argparse,json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw

def sheet(run):
 run=Path(run);trace=json.loads((run/'trace.json').read_text());n=len(trace);d=run/'raw_review';d.mkdir(exist_ok=True);s=Image.new('RGB',(1500,330),'white');draw=ImageDraw.Draw(s)
 for k,i in enumerate([0,n//4,n//2,3*n//4,n-1]):
  f=d/f'frame_{i:06d}.png'
  if not f.exists():subprocess.run(['ffmpeg','-v','error','-i',str(run/'replay.mp4'),'-vf',f'select=eq(n\\,{i})','-frames:v','1',str(f)],check=True)
  im=Image.open(f);im.thumbnail((300,300));s.paste(im,(k*300,30));draw.text((k*300,5),f'{run.name} f{i} t={trace[i]["t"]:.3f}s',fill='black')
 s.save(d/'sheet.png');return s
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True);p.add_argument('--out',required=True);a=p.parse_args();rows=[sheet(r) for r in a.runs];out=Image.new('RGB',(1500,330*len(rows)),'white')
 for i,s in enumerate(rows):out.paste(s,(0,330*i))
 out.save(a.out)
