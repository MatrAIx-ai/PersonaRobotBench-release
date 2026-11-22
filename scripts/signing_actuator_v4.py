"""Generic cubic joint command and bounded derivative feedforward, no task logic."""
import numpy as np
import math
def cubic_command(start,target,step,steps,dt):
 if not isinstance(steps,int) or steps<1 or not 0<=step<=steps or not np.isfinite(dt) or dt<=0:raise ValueError('invalid interpolation clock')
 start=np.asarray(start,float);target=np.asarray(target,float)
 if start.shape!=target.shape or not np.isfinite(start).all() or not np.isfinite(target).all():raise ValueError('invalid joint state')
 u=step/steps;s=u*u*(3-2*u)
 return start+(target-start)*s,(target-start)*(6*u*(1-u)/(steps*dt))


def bounded_steps(start,target,requested_seconds,speed_caps,dt):
 """Quantize UP, then prove the continuous cubic peak respects every cap."""
 start=np.asarray(start,float);target=np.asarray(target,float);caps=np.asarray(speed_caps,float)
 if start.shape!=target.shape or caps.shape!=start.shape or not all(np.isfinite(x).all() for x in [start,target,caps]) or np.any(caps<=0):raise ValueError('invalid state/speed bounds')
 if not math.isfinite(requested_seconds) or requested_seconds<=0 or not math.isfinite(dt) or dt<=0:raise ValueError('invalid duration/timestep')
 delta=np.abs(target-start);required=max(requested_seconds,float(np.max(1.5*delta/caps)))
 if not math.isfinite(required/dt):raise ValueError('duration overflow')
 steps=max(1,math.ceil(required/dt))
 while steps*dt<requested_seconds or np.any(1.5*delta/(steps*dt)>caps):steps+=1
 return steps
