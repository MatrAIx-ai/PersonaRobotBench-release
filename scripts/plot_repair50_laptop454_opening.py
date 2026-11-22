from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--trials',type=Path,nargs='+',required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
b=next((a.package/'input/motion_player/bundles').iterdir());z=np.load(b/'motion.npz',allow_pickle=False);clock=z['target_times_seconds'];q=z['object_quaternions_wxyz'];names=z['object_link_names'].tolist();reference=np.rad2deg(np.unwrap(-(Rotation.from_quat(q[:,names.index('bottom')][:,[1,2,3,0]]).inv()*Rotation.from_quat(q[:,names.index('top')][:,[1,2,3,0]])).as_rotvec()[:,2]));height=180+250*len(a.trials);im=Image.new('RGB',(1400,height),(250,251,253));d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
d.text((40,20),'454 | measured laptop lid opening | same original motion and clock',font=font,fill=(20,30,45));d.text((40,55),'Gray: original object reference (not commanded). Blue: actual physics. Green dots: direct lid contact >=0.05N.',font=small,fill=(50,60,75));d.text((40,82),'Dashed marker:60deg; shaded: first source opening cycle. This plot alone does not establish acceptance.',font=small,fill=(50,60,75))
rows=[]
for i,trial in enumerate(a.trials):
 m=json.loads((trial/'report.json').read_text());file=trial/'private_measured_trace.npz';assert hashlib.sha256(file.read_bytes()).hexdigest()==m['measured_trace_sha256'];x=np.load(file,allow_pickle=False);t=x['time'];angle=np.rad2deg(x['hinge_angle_rad']);contact=x['hand_force'][:,x['object_names'].tolist().index('top')].sum(1)>=.05;y0=145+i*250;x0,x1=85,1350;y1=y0+180
 def xy(time,value):return (x0+float(time)/float(clock[-1])*(x1-x0),y1-(float(value)+5)/155*180)
 d.rectangle((xy(2.4667,150)[0],y0,xy(4.4,-5)[0],y1),fill=(235,239,245))
 for value in (0,60,90,150):
  yy=xy(0,value)[1];d.line((x0,yy,x1,yy),fill=(185,190,200),width=1);d.text((20,yy-8),str(value),font=small,fill=(40,45,55))
 for tm in range(0,33,4):
  xx=xy(tm,0)[0];d.line((xx,y0,xx,y1),fill=(215,220,225),width=1);d.text((xx-4,y1+6),str(tm),font=small,fill=(40,45,55))
 mask=clock<=clock[-1];d.line([xy(tt,v) for tt,v in zip(clock[mask],reference[mask])],fill=(145,150,160),width=3)
 ids=np.flatnonzero(t<=clock[-1]);d.line([xy(t[j],angle[j]) for j in ids],fill=(40,115,220),width=3)
 for j in ids[::max(1,len(ids)//180)]:
  if contact[j]:
   xx,yy=xy(t[j],angle[j]);d.ellipse((xx-2,yy-2,xx+2,yy+2),fill=(25,145,75))
 setting=m.get('numerical_solver_probe',{});label=f"{trial.parent.name}/{trial.name} | {setting.get('physics_hz')}Hz,{setting.get('position_iterations')}/{setting.get('velocity_iterations')} iterations"
 d.text((100,y0-25),label,font=small,fill=(20,30,45));rows.append(dict(report_sha256=hashlib.sha256((trial/'report.json').read_bytes()).hexdigest(),trace_sha256=m['measured_trace_sha256']))
im.save(a.output);print(json.dumps(dict(output=str(a.output),sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),private_source_derived_plot=True,inputs=rows)))
