"""Generic model-selected hand-pose IK, without sign labels or motion recipes.

Solves released rigid joint kinematics from the current measured state. Output
is a sparse joint endpoint; execution retains the existing bounded cubic joint
interpolator. Cartesian straight-line motion or collision avoidance is NOT
implied. Every solved endpoint requires physical readback validation.
"""
import numpy as np
from scipy.optimize import least_squares
from signing_arm_kinematics_v6 import differential
from signing_arm_pose_design_v6 import predict
VERSION='GENERIC-HAND-ENDPOINT-IK-MULTISTART-15.0'
POSITION_TOLERANCE_WIDTHS=.02
AXIS_TOLERANCE=.03


def validate_goals(goals):
    if not isinstance(goals,list) or not 1<=len(goals)<=2:
        raise ValueError('one or two hand goals required')
    seen=set();out=[]
    for g in goals:
        if set(g)!={'side','palm_position_widths','palm_normal_body','palm_distal_body'}:
            raise ValueError('unknown or missing pose field')
        side=g['side']
        if side not in ['left','right'] or side in seen:
            raise ValueError('unknown or duplicate hand')
        seen.add(side)
        values=[np.asarray(g[k],float) for k in ['palm_position_widths','palm_normal_body','palm_distal_body']]
        if any(x.shape!=(3,) or not np.isfinite(x).all() for x in values):
            raise ValueError('finite 3D pose required')
        p,n,d=values
        if np.max(abs(p))>5 or abs(np.linalg.norm(n)-1)>1e-3 or abs(np.linalg.norm(d)-1)>1e-3 or abs(n@d)>1e-3:
            raise ValueError('invalid workspace bound or nonorthonormal orientation')
        out.append((side,np.r_[p,n,d]))
    return out


def solve(frame,verification,goals):
    goals=validate_goals(goals);current=differential(frame,verification);targets=[];diagnostics={}
    for side,goal in goals:
        state=current[side];lo,hi=np.asarray(state['joint_limits_rad']).T
        initial=np.clip(state['current_joint_rad'],lo+1e-7,hi-1e-7)
        def state_at(q):return differential(predict(frame,verification,side,q),verification)[side]
        def residual(q):return np.asarray(state_at(q)['measured_feature'])-goal
        def jac(q):return np.asarray(state_at(q)['jacobian_per_radian'])
        fits=[]
        # Current posture first; fixed generic rest/midrange seeds only on failure.
        # These seeds contain no sign label, source trajectory or desired recipe.
        seeds=[initial,np.clip(np.zeros_like(initial),lo+1e-7,hi-1e-7),(lo+hi)/2]
        for seed in seeds:
            candidate=least_squares(residual,seed,jac=jac,bounds=(lo+1e-7,hi-1e-7),max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10)
            candidate_error=residual(candidate.x)
            p_error=float(np.linalg.norm(candidate_error[:3]));a_error=float(max(np.linalg.norm(candidate_error[3:6]),np.linalg.norm(candidate_error[6:])))
            fits.append((candidate,candidate_error,p_error,a_error))
            if candidate.success and p_error<=POSITION_TOLERANCE_WIDTHS and a_error<=AXIS_TOLERANCE:break
        fit,error,position_error,axis_error=fits[-1]
        if not fit.success or position_error>POSITION_TOLERANCE_WIDTHS or axis_error>AXIS_TOLERANCE:
            raise ValueError(f'No accurate IK solution found from declared generic seeds: {side}, position={position_error:.6g} widths, axis={axis_error:.6g}; no goal clipping or global unreachability claim')
        targets.extend(dict(joint=n,position_rad=float(q)) for n,q in zip(state['joint_order'],fit.x))
        diagnostics[side]=dict(requested_feature=goal.tolist(),predicted_feature=(goal+error).tolist(),position_error_widths=position_error,axis_error=axis_error,evaluations=sum(x[0].nfev for x in fits),seeds_attempted=len(fits))
    return dict(version=VERSION,joint_targets=targets,diagnostics=diagnostics,physical_readback_required=True,trajectory='Existing bounded cubic JOINT interpolation, not a Cartesian path or sign-specific skill')


def readback(frame,verification,goals):
    actual=differential(frame,verification);rows={}
    for side,goal in validate_goals(goals):
        error=np.asarray(actual[side]['measured_feature'])-goal;p=float(np.linalg.norm(error[:3]));a=float(max(np.linalg.norm(error[3:6]),np.linalg.norm(error[6:])))
        rows[side]=dict(position_error_widths=p,axis_error=a,passed=p<=POSITION_TOLERANCE_WIDTHS and a<=AXIS_TOLERANCE)
    return rows
