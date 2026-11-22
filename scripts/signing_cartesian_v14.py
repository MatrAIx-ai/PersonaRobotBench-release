"""Bounded generic endpoint feasibility with separate accuracy constraints.

An unconstrained least-squares optimum can violate position accuracy while
leaving unused angular tolerance. A deterministic constrained second stage
checks the actual conjunction of all three norms. No goal/limit is relaxed.
"""
import numpy as np
from scipy.optimize import least_squares,minimize
from signing_cartesian_v9 import validate_goals,readback,POSITION_TOLERANCE_WIDTHS,AXIS_TOLERANCE
from signing_arm_kinematics_v6 import differential
from signing_arm_pose_design_v6 import predict
VERSION='GENERIC-HAND-ENDPOINT-CONSTRAINED-14.0'
# Stricter prediction bounds leave physical tracking margin. Public readback
# remains exactly0.02 widths /0.03 axis norm. Existing independent endpoint
# tracking controls measured <0.00013 widths and <0.00025 axis norm.
PREDICTION_BOUNDS=.95*np.array([POSITION_TOLERANCE_WIDTHS,AXIS_TOLERANCE,AXIS_TOLERANCE])

def fit_endpoint(frame,verification,side,goal):
    goal=np.asarray(goal,float);state=differential(frame,verification)[side]
    lo,hi=np.asarray(state['joint_limits_rad']).T;lower=lo+1e-7;upper=hi-1e-7
    initial=np.clip(state['current_joint_rad'],lower,upper)
    def at(q):return differential(predict(frame,verification,side,q),verification)[side]
    def error(q):return np.asarray(at(q)['measured_feature'])-goal
    def jac(q):return np.asarray(at(q)['jacobian_per_radian'])
    first=least_squares(error,initial,jac=jac,bounds=(lower,upper),max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    q=first.x;first_norms=np.linalg.norm(error(q).reshape(3,3),axis=1);stage='least_squares';iterations=0;optimizer_success=bool(first.success)
    def constraints(x):return 1-np.sum(error(x).reshape(3,3)**2,axis=1)/PREDICTION_BOUNDS**2
    def constraint_jac(x):
        e=error(x);J=jac(x)
        return np.array([-2*(e[3*i:3*i+3]@J[3*i:3*i+3])/PREDICTION_BOUNDS[i]**2 for i in range(3)])
    if np.any(first_norms>PREDICTION_BOUNDS):
        origin=q.copy()
        fit=minimize(lambda x:float(np.sum((x-origin)**2)),origin,jac=lambda x:2*(x-origin),bounds=list(zip(lower,upper)),constraints=[dict(type='ineq',fun=constraints,jac=constraint_jac)],method='SLSQP',options=dict(maxiter=120,ftol=1e-12))
        # Retain only a numerically better bounded candidate for diagnostics.
        if np.isfinite(fit.x).all() and np.max(np.linalg.norm(error(fit.x).reshape(3,3),axis=1)/PREDICTION_BOUNDS)<np.max(first_norms/PREDICTION_BOUNDS):q=fit.x
        stage='constrained_norm_feasibility';iterations=int(fit.nit);optimizer_success=bool(fit.success)
    feature=np.asarray(at(q)['measured_feature']);norms=np.linalg.norm((feature-goal).reshape(3,3),axis=1)
    feasible=bool(np.isfinite(q).all() and np.all(q>=lower) and np.all(q<=upper) and np.all(norms<=PREDICTION_BOUNDS+1e-10))
    return q,dict(feasible=feasible,stage=stage,requested_feature=goal.tolist(),predicted_feature=feature.tolist(),position_error_widths=float(norms[0]),axis_error=float(max(norms[1:])),group_residuals=norms.tolist(),first_group_residuals=first_norms.tolist(),prediction_bounds=PREDICTION_BOUNDS.tolist(),least_squares_evaluations=int(first.nfev),constraint_iterations=iterations,optimizer_success=optimizer_success,acceptance_basis='Finite bounded joints and separately verified tighter residual norms, not optimizer status alone; global infeasibility is not proven')

def solve(frame,verification,goals):
    targets=[];diagnostics={};current=differential(frame,verification)
    for side,goal in validate_goals(goals):
        q,result=fit_endpoint(frame,verification,side,goal)
        if not result['feasible']:raise ValueError(f"No feasible endpoint found within bounded solver: {side}, position={result['position_error_widths']:.6g} widths, axis={result['axis_error']:.6g}; unchanged public accuracy, no goal clipping")
        targets.extend(dict(joint=n,position_rad=float(x)) for n,x in zip(current[side]['joint_order'],q));diagnostics[side]=result
    return dict(version=VERSION,joint_targets=targets,diagnostics=diagnostics,physical_readback_required=True,trajectory='Unchanged bounded cubic JOINT interpolation; no sign-specific skill or automatic collision avoidance')
