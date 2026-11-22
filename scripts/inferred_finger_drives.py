"""Experimental bounded-force finger actuation; not a policy or object tether."""
import numpy as np


def configure(stage, initial, max_torque=.3, gain_units='USD_DEGREES', stiffness=5., damping=.05):
    from pxr import UsdPhysics
    # Conservative uniform bound: the pinned Menagerie G1 hand model declares
    # 1.4 Nm for every finger joint except thumb_0 (2.45 Nm). Imported USD
    # defaults of 100 Nm are not used. These are model limits, not calibration.
    # ac6b2b09983786f3036cab1000221017fa2193b4/unitree_g1/g1_with_hands.xml
    assert 0 < max_torque <= 1.4
    assert gain_units in ('USD_DEGREES','SI_RADIANS')
    # The matched public Menagerie G1 model uses position kp=500. Keep the
    # independent motor torque cap; higher stiffness never grants extra torque.
    assert 0<stiffness<=500 and 0<damping<=1.
    scale=np.pi/180 if gain_units=='SI_RADIANS' else 1.
    drives = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in initial:
            joint = UsdPhysics.RevoluteJoint(prim)
            body=str(joint.GetBody1Rel().GetTargets()[0])
            assert any(body.startswith('/World/Robot/'+side+'_hand/') and prim.GetName().startswith(side+'_hand_')
                       for side in ('left','right'))
            drive = UsdPhysics.DriveAPI.Apply(prim,'angular')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(stiffness*scale)
            drive.CreateDampingAttr(damping*scale)
            drive.CreateMaxForceAttr(max_torque)
            drive.CreateTargetVelocityAttr(0.)
            drive.CreateTargetPositionAttr(float(np.rad2deg(initial[prim.GetName()])))
            drives[prim.GetName()] = drive.GetTargetPositionAttr()
    assert set(drives) == set(initial), 'Every inferred finger must have a physical drive'
    return drives


def target(drives, positions):
    for name, attr in drives.items():
        attr.Set(float(np.rad2deg(positions[name])))
