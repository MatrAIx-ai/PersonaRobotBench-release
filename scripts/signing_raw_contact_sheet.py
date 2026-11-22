"""Extract labelled measured-video frames; never marks them visually reviewed."""
import argparse,hashlib,json,subprocess
from pathlib import Path
from fractions import Fraction
import numpy as np
from PIL import Image,ImageDraw

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--frames',type=int,nargs='+',required=True);p.add_argument('--crop',type=int,nargs=4);a=p.parse_args()
    trace=json.loads((a.run/'trace.json').read_text());video=a.run/'replay.mp4'
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,r_frame_rate,width,height','-of','json',str(video)],text=True))['streams'][0]
    if int(probe['nb_read_frames'])!=len(trace) or Fraction(probe['r_frame_rate'])!=30:raise ValueError('video does not match dense measured frame count/fps')
    if len(set(a.frames))!=len(a.frames) or any(n<0 or n>=len(trace) for n in a.frames):raise ValueError('invalid or duplicate frame selection')
    crop=a.crop or [0,0,probe['width'],probe['height']];x0,y0,x1,y1=crop
    if not 0<=x0<x1<=probe['width'] or not 0<=y0<y1<=probe['height']:raise ValueError('crop outside actual video')
    a.out.mkdir(parents=True,exist_ok=False);w,h=x1-x0,y1-y0;cols=min(2,len(a.frames));sheet=Image.new('RGB',(cols*w,((len(a.frames)+cols-1)//cols)*(h+22)),'white');draw=ImageDraw.Draw(sheet);std=[]
    for j,n in enumerate(a.frames):
        path=a.out/f'frame_{n:06d}.png'
        subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(video),'-vf',f'select=eq(n\\,{n})','-vsync','0','-frames:v','1',str(path)],check=True)
        im=Image.open(path).convert('RGB').crop(tuple(crop));std.append(float(np.asarray(im).std()));x,y=(j%cols)*w,(j//cols)*(h+22);sheet.paste(im,(x,y+22));draw.text((x+4,y+3),f'Actual raw frame {n}; measured t={trace[n]["t"]:.3f}s',fill='black')
    sheet.save(a.out/'sheet.png');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();files=[a.run/'trace.json',a.run/'verification.json',video,a.out/'sheet.png']+list(a.out.glob('frame_*.png'))
    result=dict(status='FRAMES_EXTRACTED_NOT_YET_VISUALLY_REVIEWED',frames=a.frames,raw_video_frames=len(trace),fps=30,crop=crop,pixel_std=std,bindings={str(p):sha(p) for p in files},scope='Native raw-video pixels with crop and external labels only. Not a new simulation, saved-state readback audit, semantic score or automatic visual review.')
    (a.out/'bindings.json').write_text(json.dumps(result,indent=2));print(result['status'])
if __name__=='__main__':main()
