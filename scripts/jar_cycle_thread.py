"""Explicit compliant jar/lid screw interaction; never a controller or pose setter.

Uses the existing jar route's spring, helix reaction and implicit tilt damping.
Adds measured re-engagement at the exposed thread lead for a complete cycle.
The fixed jar represents a declared bench clamp; reactions are still recorded
and applied equally/oppositely. This is not a geometric thread reconstruction.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from components_jar_cycle_metrics import THREAD, LID_CLOSED


class Thread:
    def __init__(self):
        self.engaged=True;self.angle=0.;self.last_yaw=0.;self.previous=None
        self.releases=0;self.reengagements=0;self.cleared=False

    def step(self, position, quaternion, dt):
        p=np.array(position,float);r=Rotation.from_quat(np.array(quaternion)[[1,2,3,0]])
        yaw=r.as_euler('xyz')[2];delta=np.arctan2(np.sin(yaw-self.last_yaw),np.cos(yaw-self.last_yaw))
        self.angle+=delta;self.last_yaw=yaw
        gap=p[2]-LID_CLOSED[2];lead=THREAD['pitch_m']/(2*np.pi)
        velocity=np.zeros(3) if self.previous is None else (p-self.previous[0])/dt
        angular=np.zeros(3) if self.previous is None else (r*self.previous[1].inv()).as_rotvec()/dt
        angular[2]=delta/dt
        tilt=r.as_rotvec()[:2]
        if not self.engaged and gap>.02:self.cleared=True
        if self.engaged and self.angle>=2*np.pi and gap>=THREAD['pitch_m']-.001:
            self.engaged=False;self.releases+=1
        elif not self.engaged and self.cleared and 2*np.pi-.10<self.angle<2*np.pi-.015 and np.linalg.norm(p[:2])<.002 and abs(gap-THREAD['pitch_m'])<.001 and angular[2]<-.02 and np.linalg.norm(tilt)<.05:
            self.engaged=True;self.reengagements+=1;self.cleared=False
        force=np.zeros(3);torque=np.zeros(3)
        if self.engaged:
            force=-np.array([THREAD['radial_stiffness']*p[0],THREAD['radial_stiffness']*p[1],THREAD['axial_stiffness']*(gap-lead*self.angle)])-THREAD['damping']*velocity
            force=np.clip(force,-THREAD['force_limit_n'],THREAD['force_limit_n'])
            mass,radius,height=THREAD['lid_mass_kg'],THREAD['lid_radius_m'],THREAD['lid_height_m']
            inertia=mass*(3*radius**2+height**2)/12;iz=.5*mass*radius**2
            torque[:2]=(-.7*(tilt+dt*angular[:2])-.02*angular[:2])/(1+.02*dt/inertia+.7*dt*dt/inertia)
            helix=-force[2]*lead
            torque[2]=helix+np.clip(-angular[2]*iz/dt-helix,-THREAD['friction_nm'],THREAD['friction_nm'])
            torque=np.clip(torque,-THREAD['torque_limit_nm'],THREAD['torque_limit_nm'])
        self.previous=(p.copy(),r)
        return force,torque
