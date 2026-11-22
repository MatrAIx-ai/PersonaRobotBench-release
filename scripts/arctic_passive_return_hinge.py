"""Authored zero-rest passive return hinge; not captured-object calibration."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

def configure(joint,top_link_xml,author_effort_Nm):
    from pxr import UsdPhysics
    inertial=top_link_xml.find('inertial');mass=float(inertial.find('mass').get('value'))
    origin=inertial.find('origin');com=np.fromstring(origin.get('xyz'),sep=' ')
    rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ')
    rotation=Rotation.from_euler('xyz',rpy).as_matrix()
    v=inertial.find('inertia')
    inertia=np.array([[float(v.get('ixx')),float(v.get('ixy')),float(v.get('ixz'))],
                      [float(v.get('ixy')),float(v.get('iyy')),float(v.get('iyz'))],
                      [float(v.get('ixz')),float(v.get('iyz')),float(v.get('izz'))]])
    rotated=rotation@inertia@rotation.T
    assert np.linalg.eigvalsh(rotated).min()>0
    axis=np.array([0.,0.,-1.])
    axis_inertia=float(axis@rotated@axis+mass*(com@com-(axis@com)**2))
    gravity_bound=mass*9.81*float(np.linalg.norm(com[:2]))
    stiffness=gravity_bound/(np.pi/2)
    damping=2*np.sqrt(stiffness*axis_inertia)
    cap=min(2*gravity_bound,author_effort_Nm)
    assert stiffness>0 and damping>0 and cap>0
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')
    drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(float(np.deg2rad(stiffness)))
    drive.CreateDampingAttr(float(np.deg2rad(damping)));drive.CreateMaxForceAttr(cap)
    drive.CreateTargetPositionAttr(0.);drive.CreateTargetVelocityAttr(0.)
    return dict(variant='AUTHORED_PASSIVE_CLOSED_REST_RETURN_HINGE',
        stiffness_Nm_per_rad=stiffness,damping_Nm_s_per_rad=float(damping),maximum_torque_Nm=cap,
        rest_angle_rad=0.,axis_inertia_about_joint_kg_m2=axis_inertia,maximum_gravity_moment_Nm=gravity_bound,
        inertial_origin_rpy_rad=rpy.tolist(),inertia_rotation_applied=True,
        parameter_rule='K=author maximum gravity moment/(pi/2); D=2*sqrt(K*author joint-axis inertia); torque cap=min(2*gravity moment,author effort)',
        law='Fixed zero-rest spring and viscous damping; USD force drive, no runtime object target changes',
        passivity_scope='Positive K and D, closed rest fixed before simulation; no active reference or initial preload beyond the unchanged source initial angle. No measured motor-effort claim.',
        source_capture_hinge_mechanics_measured=False,not_canonical_captured_object=True,
        shared_rule_for_object_class=True,source_URDF_or_motion_modified=False,
        object_runtime_commands=0,task_score_used_to_choose_parameters=False,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
