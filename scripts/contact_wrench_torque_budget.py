"""Optimistic point-contact LP; not motor telemetry or a physics certificate."""
import numpy as np
from scipy.optimize import linprog

def minimum_contact_torque_factor(contacts,joints,force,torque,center,friction=.9,cone_sides=32):
    """Minimize max abs contact-only joint moment / declared torque cap.

    Each contact provides point, inward normal and ancestor joint names. A palm
    contact may have no motor ancestors. Finger gravity/inertia, finite patches,
    drive compliance and contact acquisition are deliberately not certified.
    The friction polygon is inscribed; infeasibility is model-specific.
    """
    assert 0<friction<=2 and cone_sides>=8 and contacts and joints
    center=np.asarray(center,float);force=np.asarray(force,float);torque=np.asarray(torque,float)
    names=list(joints);columns=[];moments=[]
    for contact in contacts:
        n=np.asarray(contact['normal'],float);n/=np.linalg.norm(n)
        point=np.asarray(contact['point'],float)
        u=np.cross(n,np.eye(3)[int(np.argmin(abs(n)))]);u/=np.linalg.norm(u);v=np.cross(n,u)
        for theta in np.linspace(0,2*np.pi,cone_sides,endpoint=False):
            f=n+friction*(u*np.cos(theta)+v*np.sin(theta));columns.append(np.r_[f,np.cross(point-center,f)])
            moments.append([float(np.dot(joints[name]['axis'],np.cross(point-np.asarray(joints[name]['position']),-f))) if name in contact['ancestors'] else 0. for name in names])
    wrench=np.array(columns).T;moment=np.array(moments).T;caps=np.array([joints[name]['cap_Nm'] for name in names]);assert np.all(caps>0)
    # Last variable is maximum normalized joint contact moment, not a gain.
    constraints=np.r_[np.c_[moment,-caps],np.c_[-moment,-caps]]
    fit=linprog(np.r_[np.full(wrench.shape[1],1e-7),1.],A_eq=np.c_[wrench,np.zeros(6)],b_eq=np.r_[force,torque],A_ub=constraints,b_ub=np.zeros(2*len(names)),bounds=(0,None),method='highs')
    result=dict(status='OPTIMISTIC_POINT_CONTACT_MODEL_FEASIBLE' if fit.success else 'INFEASIBLE_INSCRIBED_POINT_CONTACT_MODEL',friction=friction,cone_sides=cone_sides,scope='Contact moment only; excludes finger gravity/inertia, drive/patch dynamics; no task success claim')
    if fit.success:result.update(minimum_normalized_contact_moment=float(fit.x[-1]),joint_contact_moments_Nm=dict(zip(names,(moment@fit.x[:-1]).tolist())),equality_residual=float(np.linalg.norm(wrench@fit.x[:-1]-np.r_[force,torque])))
    return result
