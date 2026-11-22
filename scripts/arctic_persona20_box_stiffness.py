"""Read-only local Jacobian/drive check for the bounded406 thumb calibration."""
import argparse
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdPhysics
import arctic_g1_kinematics as ik
import arctic_persona_pilot as common


def inspect(candidate,plan_path,fit_path,calibration_path,out):
    model,spec=ik.load_candidate(candidate)
    common.require(spec['number']==406,'Exact406 only')
    plan=json.loads(plan_path.read_text());fit=json.loads(fit_path.read_text())['results'][0]
    calibration=json.loads(calibration_path.read_text())['calibration']
    q=dict(spec['initial_joint_positions_rad'])
    for action in plan['steps']:q.update(action['joint_targets_rad'])
    feature=fit['features'][1];common.require(feature['link']=='right_thumb_elastomer','Wrong measured pad')
    local=np.r_[feature['point_body_m'],1.];pose=model.forward(q,feature['body'])
    normal=pose[:3,:3]@feature['outward_normal_body'];point=(pose@local)[:3]
    stage=Usd.Stage.Open(str(candidate/spec['scene']));rows=[]
    for name,value in q.items():
        if not name.startswith('right_'):continue
        lo,hi=spec['joints'][name]['limits_rad'];step=1e-6 if value+1e-6<hi else -1e-6
        moved=(model.forward({**q,name:value+step},feature['body'])@local)[:3]
        jac=float(((moved-point)/step)@normal)
        if abs(jac)<1e-9:continue
        drive=UsdPhysics.DriveAPI(stage.GetPrimAtPath(spec['joints'][name]['path']),'angular')
        stiffness=float(drive.GetStiffnessAttr().Get());cap=float(drive.GetMaxForceAttr().Get())
        common.require(stiffness>0 and cap>0,'Missing original native drive')
        rows.append({'joint':name,'normal_jacobian_m_per_rad':jac,
            'native_angular_drive_stiffness':stiffness,'native_angular_max_force':cap,
            'compliance_term_J_squared_over_K':jac*jac/stiffness,
            'incremental_generalized_torque_at_1p5N_Nm':1.5*abs(jac)})
    prediction=sum(r['compliance_term_J_squared_over_K']for r in rows)
    empirical=calibration['empirical_normal_compliance_m_per_N']
    result={'schema':'arctic.persona20.native_drive_compliance_diagnostic/1','source':406,
        'rows':rows,'linearized_free_chain_compliance_m_per_N':prediction,
        'empirical_two_control_compliance_m_per_N':empirical,
        'relative_prediction_difference':abs(prediction-empirical)/empirical,
        'formula':'C = sum((normal dot d(pad_point)/dq_i)^2 / angular_drive_stiffness_i)',
        'unit_convention':'Finite differences use native command radians. Stiffness is interpreted in the native PhysX angular force-drive convention; values above are read unchanged from the composed original USD.',
        'limitations':['Small-displacement free-chain estimate; simultaneous middle contact, gravity-load changes, damping and contact solver compliance are omitted.',
            'Generalized torque is only incremental J-transpose times target normal force, not a measured actuator torque or total gravity load.',
            'Agreement at0.161N does not certify1.5N extrapolation, cooked normals, force opposition, collision penetration or physical success.'],
        'inputs':[common.artifact(p)for p in [candidate/'g1_candidate.json',candidate/spec['scene'],plan_path,fit_path,calibration_path,Path(__file__),Path(ik.__file__)]],
        'native_configuration_changed':False,'new_simulations':0,'model_calls':0}
    common.write(out,result);print(json.dumps({'predicted_compliance':prediction,'empirical_compliance':empirical,'relative_difference':result['relative_prediction_difference']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['candidate','plan','fit','calibration','out']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();inspect(a.candidate.resolve(),a.plan.resolve(),a.fit.resolve(),a.calibration.resolve(),a.out.resolve())
