"""Measured, mutually exclusive quiescent-ready/active phases; no task/action text.
Units: shoulder widths and seconds. Deadband is explicit, never a best-window search.
"""
import numpy as np
READY_SPEED=.04
ACTIVE_SPEED=.08
VELOCITY_UNCERTAINTY=.005
READY_FRAMES=6

def phases(t,position,valid_pose):
 t=np.asarray(t,float);p=np.asarray(position,float);good=np.asarray(valid_pose,bool)
 if t.ndim!=1 or len(t)<12 or p.shape!=(len(t),3) or good.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(p).all() or not np.allclose(np.diff(t),1/30,atol=1e-6):raise ValueError('invalid 30fps measured series')
 velocity=np.diff(p,axis=0)/np.diff(t)[:,None];speed=np.linalg.norm(velocity,axis=1)
 quiet=speed+VELOCITY_UNCERTAINTY<=READY_SPEED
 start=None
 for i in range(len(t)-READY_FRAMES+1):
  j=i+READY_FRAMES-1
  if good[i:j+1].all() and quiet[i:j].all() and np.max(np.linalg.norm(p[i:j+1]-p[i],axis=1))<=.02:
   start=j;break
 result=dict(ready_frame=start,runs=[],quiet_intervals=quiet.tolist(),uncertain_intervals=((speed+VELOCITY_UNCERTAINTY>READY_SPEED)&(speed-VELOCITY_UNCERTAINTY<=ACTIVE_SPEED)).tolist())
 if start is None:return result
 current=None
 for i in range(start,len(velocity)):
  lateral=float(velocity[i,1]);direction=1 if lateral>0 else -1
  definitely_active=abs(lateral)-VELOCITY_UNCERTAINTY>ACTIVE_SPEED
  if current is None:
   if definitely_active:current=dict(sign=direction,first=i,last=i+1);result['runs'].append(current)
  elif definitely_active and direction!=current['sign']:
   current=dict(sign=direction,first=i,last=i+1);result['runs'].append(current)
  elif quiet[i]:current=None
  else:current['last']=i+1
 return result
