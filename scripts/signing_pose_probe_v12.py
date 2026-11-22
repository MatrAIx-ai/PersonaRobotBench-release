"""Read-only, model-selected generic IK feasibility query.

The returned pose is a rigid-kinematics prediction, not a measurement or an
executed command. It contains neither sign-specific goals nor joint recipes.
Only an explicit subsequent move_hand_pose may actuate the robot.
"""
import copy,json,os
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from signing_cartesian_v9 import validate_goals, POSITION_TOLERANCE_WIDTHS, AXIS_TOLERANCE
from signing_arm_kinematics_v6 import differential
from signing_arm_pose_design_v6 import predict


def probe(frame, verification, goals):
    rows={};predicted=copy.deepcopy(frame);solutions={}
    for side,goal in validate_goals(goals):
        state=differential(frame,verification)[side]
        lo,hi=np.asarray(state['joint_limits_rad']).T
        initial=np.clip(state['current_joint_rad'],lo+1e-7,hi-1e-7)
        def state_at(q):return differential(predict(frame,verification,side,q),verification)[side]
        def residual(q):return np.asarray(state_at(q)['measured_feature'])-goal
        fit=least_squares(residual,initial,jac=lambda q:np.asarray(state_at(q)['jacobian_per_radian']),bounds=(lo+1e-7,hi-1e-7),max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        feature=np.asarray(state_at(fit.x)['measured_feature']);error=feature-goal
        p=float(np.linalg.norm(error[:3]));a=float(max(np.linalg.norm(error[3:6]),np.linalg.norm(error[6:])))
        solutions[side]=fit.x.copy()
        predicted=predict(predicted,verification,side,fit.x)
        rows[side]=dict(requested_goal=dict(side=side,palm_position_widths=goal[:3].tolist(),palm_normal_body=goal[3:6].tolist(),palm_distal_body=goal[6:].tolist()),estimated_reachable_goal=dict(side=side,palm_position_widths=feature[:3].tolist(),palm_normal_body=feature[3:6].tolist(),palm_distal_body=feature[6:].tolist()),requested_goal_feasible=bool(fit.success and p<=POSITION_TOLERANCE_WIDTHS and a<=AXIS_TOLERANCE),position_residual_widths=p,axis_residual=a,optimizer_converged=bool(fit.success))
    geometry=predicted_geometry(predicted,verification)
    path=[]
    for fraction in [.25,.5,.75]:
        intermediate=copy.deepcopy(frame)
        for side,q in solutions.items():
            current=np.asarray(differential(frame,verification)[side]['current_joint_rad'])
            intermediate=predict(intermediate,verification,side,current+fraction*(q-current))
        path.append(dict(joint_interpolation_fraction=fraction,collision=collision_geometry(intermediate,verification)))
    return dict(predicted_endpoint_geometry=geometry,predicted_path_samples=path,version='GENERIC-READONLY-POSE-GEOMETRY-PROBE-12.0',hands=rows,measurement=False,actuation_performed=False,scope='Local nonlinear rigid-joint estimate from current measured state, not proof of global reachability or collision-free paths. Returned alternative is not automatically executed; model must select any subsequent goal. No task-specific recipe.',endpoint_accuracy=dict(position_widths=POSITION_TOLERANCE_WIDTHS,axis_vector_norm=AXIS_TOLERANCE))


def collision_geometry(frame,verification):
    from signing_hand_contact_v7 import HandMeshes
    root=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
    mapping=json.loads((root/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json').read_text())
    return HandMeshes(mapping).measure(frame,verification)

def predicted_geometry(frame,verification):
    from signing_surface_queries_v10 import SurfaceQueries
    root=Path(os.environ.get('PRB_RUNTIME_ROOT',Path(__file__).resolve().parents[1]))
    mapping=json.loads((root/'outputs/claims/full_plan_20261022/book_v7/hand_collision_map.json').read_text())
    query=SurfaceQueries(mapping);pairs=[]
    for side,opposite in [('left','right'),('right','left')]:
        for digit in ['thumb','index','middle','ring','pinky']:
            pairs.append(query.pair(frame,verification,side+'_'+digit+'_elastomer',opposite+'_hand_C_MC'))
    return dict(collision=collision_geometry(frame,verification),fingertip_to_opposite_palm=pairs,measurement=False,scope='Predicted rigid endpoint geometry, not task acceptance. Three interior samples do not certify continuous path safety. Finger shape is the current measured shape, unchanged by arm IK.')
