"""Explicit uncalibrated passive object hinge variant; no robot reference edits."""
from pathlib import Path
import hashlib
import numpy as np

def parameters(mass_kg,com_joint_m,author_effort_Nm,gravity_m_s2=9.81):
    com=np.asarray(com_joint_m,float)
    assert mass_kg>0 and com.shape==(3,) and np.isfinite(com).all() and author_effort_Nm>0
    # Shared geometry/mass rule, not a per-clip fit to a success score. A zero
    # velocity viscous brake dissipates energy and has no position reference.
    gravity_bound=mass_kg*gravity_m_s2*float(np.linalg.norm(com[:2]))
    torque=min(1.2*gravity_bound,author_effort_Nm)
    assert torque>0
    return dict(damping_Nm_s_per_rad=30.,maximum_torque_Nm=torque,
                maximum_gravitational_hinge_torque_Nm=gravity_bound,
                gravity_m_s2=gravity_m_s2,mass_kg=mass_kg,top_COM_joint_m=com.tolist())

def configure(joint,top_link_xml,author_effort_Nm):
    from pxr import UsdPhysics
    inertial=top_link_xml.find('inertial')
    mass=float(inertial.find('mass').get('value'))
    origin=inertial.find('origin');assert origin is not None
    com=np.fromstring(origin.get('xyz'),sep=' ')
    spec=parameters(mass,com,author_effort_Nm)
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')
    drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(float(np.deg2rad(spec['damping_Nm_s_per_rad'])))
    drive.CreateMaxForceAttr(spec['maximum_torque_Nm']);drive.CreateTargetVelocityAttr(0.)
    return dict(**spec,raw_USD_damping_torque_s_per_degree=float(np.deg2rad(spec['damping_Nm_s_per_rad'])),
        joint_path=str(joint.GetPath()),position_reference_used=False,velocity_target_rad_s=0.,
        law='tau=clip(-D*relative_angular_velocity, -maximum_torque, +maximum_torque)',
        passivity='Nonpositive torque-times-relative-velocity by configured damping law; not a measured motor-torque claim',
        source_capture_hinge_friction_measured=False,shared_rule_for_same_object_class=True,
        source_URDF_or_motion_modified=False,object_runtime_commands=0,
        provenance='Separate authored finite passive brake. D=30 SI and cap=1.2*author-model maximum gravity moment, bounded by author joint effort; no observed hinge calibration or task-score fit.',
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
