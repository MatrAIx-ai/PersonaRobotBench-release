"""Limited point-contact static-load diagnostic; not a grasp/task certificate."""
import numpy as np
from scipy.optimize import linprog


def static_load_test(normals,radius,mass,friction=.5,normal_force_limit=10.,load_direction=(0.,0.,1.)):
    normals=np.asarray(normals,float);assert normals.ndim==2 and normals.shape[1]==3
    assert radius>0 and mass>0 and 0<friction<=2 and normal_force_limit>0
    normals=normals/np.linalg.norm(normals,axis=1)[:,None];columns=[];owners=[]
    for i,n in enumerate(normals):
        basis=np.eye(3)[int(np.argmin(abs(n)))];u=np.cross(n,basis);u/=np.linalg.norm(u);v=np.cross(n,u)
        point=-radius*n
        for theta in np.linspace(0,2*np.pi,16,endpoint=False):
            force=n+friction*(np.cos(theta)*u+np.sin(theta)*v)
            columns.append(np.r_[force,np.cross(point,force)/radius]);owners.append(i)
    direction=np.asarray(load_direction,float);assert direction.shape==(3,) and np.isfinite(direction).all() and np.linalg.norm(direction)>0
    direction=direction/np.linalg.norm(direction)
    wrench=np.asarray(columns).T;load=np.r_[direction*mass*9.81,np.zeros(3)]
    bound=np.array([[float(owner==i) for owner in owners] for i in range(len(normals))])
    fit=linprog(np.ones(len(columns)),A_eq=wrench,b_eq=load,A_ub=bound,
        b_ub=np.full(len(normals),normal_force_limit),bounds=(0,None),method='highs')
    unrestricted=np.linalg.norm(wrench@np.linalg.lstsq(wrench,load,rcond=None)[0]-load)
    result=dict(status='FEASIBLE_LIMITED_STATIC_LOAD_MODEL' if fit.success else 'INFEASIBLE_LIMITED_STATIC_LOAD_MODEL',
        contact_count=len(normals),friction_coefficient_assumed=friction,normal_force_cap_N=normal_force_limit,
        radius_m=radius,mass_kg=mass,unrestricted_point_force_residual_N_equivalent=float(unrestricted),
        support_load_direction=direction.tolist(),
        interpretation='Geometry diagnosis only; finite contact patches, actual drive torque and measured dynamics remain to validate',
        physical_success='NOT_VALIDATED')
    if fit.success:result['normal_forces_N']=(bound@fit.x).tolist()
    return result
