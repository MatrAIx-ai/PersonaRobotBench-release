"""Extract unreviewed raw and saved-state near review sheets for an executed episode (no simulation)."""
import argparse,json,subprocess,sys
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path('/home/yixuan41/prb-B12-20261019')
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--crop',type=int,nargs=4,default=[260,90,700,560]);a=p.parse_args();run=a.run.resolve();raw=run/'job/evidence';near=run/'job/evidence_review_attempt01'
 n=len(json.loads((raw/'trace.json').read_text()));picks=sorted({0,n//6,n//3,n//2,(2*n)//3,(5*n)//6,n-1})
 if not (run/'raw_review').exists():subprocess.run([sys.executable,str(ROOT/'scripts/signing_raw_contact_sheet.py'),'--run',str(raw),'--out',str(run/'raw_review'),'--frames',*map(str,picks),'--crop',*map(str,a.crop)],check=True)
 images=sorted(near.glob('frame_*.png'))
 if images and not (near/'review_sheet.png').exists():
  ims=[Image.open(x).convert('RGB') for x in images];w,h=ims[0].size;cols=min(3,len(ims));rows=(len(ims)+cols-1)//cols
  sheet=Image.new('RGB',(cols*w,rows*(h+22)),'white');draw=ImageDraw.Draw(sheet)
  for j,(x,im) in enumerate(zip(images,ims)):
   px,py=(j%cols)*w,(j//cols)*(h+22);sheet.paste(im,(px,py+22));draw.text((px+4,py+3),f'Saved-state near render {x.stem}',fill='black')
  sheet.save(near/'review_sheet.png')
 print(run/'raw_review/sheet.png',near/'review_sheet.png')
if __name__=='__main__':main()
