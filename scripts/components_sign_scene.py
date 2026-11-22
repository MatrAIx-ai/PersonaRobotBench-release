"""A physical wrist actuator for the scoped WLASL signing pilot.

This reuses the externally supplied Sharpa hand and its 22 finger drives. The
wrist is an additional driven revolute joint attached to a fixed motor base.
Nothing here plays a source trajectory or writes a dynamic body's pose after
initialization. This authored fixture is not a reconstructed signer or room.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from components_hands import build_scene as build_fixed_hand_scene


WRIST_JOINT_NAME = "wrist_pitch"
WRIST_LIMIT_RAD = .95


def measured_wrist_pitch(quaternion_wxyz, neutral_quaternion_wxyz):
    """Signed world-X rotation from measured palm orientation, in radians.

    The physical joint's frames both equal the world frame at q=0. Its X axis
    therefore is world +X, even though the hand's local palm frame is rotated.
    The permitted range is strictly within pi, so this rotation-vector
    projection is unambiguous. It does not read the commanded joint target.
    """
    q = np.asarray(quaternion_wxyz, dtype=float)
    neutral = np.asarray(neutral_quaternion_wxyz, dtype=float)
    current_r = Rotation.from_quat(q[[1, 2, 3, 0]])
    neutral_r = Rotation.from_quat(neutral[[1, 2, 3, 0]])
    return float((current_r * neutral_r.inv()).as_rotvec()[0])


def build_scene(path, asset=None):
    """Create 23-DOF hand fixture; return the existing hand bindings plus wrist.

    Use ``Articulation('/World/Hand', ...)`` as for components_hands.py. Runtime
    q values use radians, whereas USD angular limits/drive targets use degrees.
    ``spec['wrist_joint_name']`` identifies the new DOF without assuming order.
    ``spec['links']`` includes the fixed motor body for measured-pose rendering.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    path = Path(path)
    spec = build_fixed_hand_scene(path, asset)
    stage = Usd.Stage.Open(str(path))
    stage.RemovePrim("/World/WristFixture")
    hand = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Hand"))

    # Derive the mounting orientation from the robot asset only: palm-to-middle
    # finger points up and the index-to-pinky span determines the lateral axis.
    # This is a robot fixture convention, not a human handedness annotation.
    cache = UsdGeom.XformCache()
    palm_path = spec["links"]["right_hand_C_MC"]
    xyz = lambda name: np.asarray(cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(spec["links"][name])).ExtractTranslation())
    longitudinal = xyz("right_middle_PP") - xyz("right_hand_C_MC")
    longitudinal /= np.linalg.norm(longitudinal)
    lateral = xyz("right_index_PP") - xyz("right_pinky_PP")
    lateral -= longitudinal * np.dot(lateral, longitudinal)
    lateral /= np.linalg.norm(lateral)
    adjustment = Rotation.align_vectors([[0., 0., 1.], [1., 0., 0.]],
                                        [longitudinal, lateral])[0]
    old = np.asarray(cache.GetLocalToWorldTransform(hand.GetPrim())).T
    new = np.eye(4)
    new[:3, :3] = adjustment.as_matrix() @ old[:3, :3]
    new[:3, 3] = [0., 0., .72]
    hand.MakeMatrixXform().Set(Gf.Matrix4d(new.T.tolist()))
    cache = UsdGeom.XformCache()
    palm_matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm_path))
    palm_pos = np.asarray(palm_matrix.ExtractTranslation())
    palm_quat = palm_matrix.ExtractRotationQuat()
    neutral = np.r_[float(palm_quat.GetReal()), np.asarray(palm_quat.GetImaginary())]

    # An added fixed base makes the wrist an ordinary articulation DOF. Keeping
    # the imported articulation root on the moving palm would incorrectly
    # exclude or constrain the new world-to-palm hinge on some PhysX versions.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if "PhysxArticulationAPI" in prim.GetAppliedSchemas():
                prim.RemoveAppliedSchema("PhysxArticulationAPI")
    anchor_path = "/World/Hand/WristMotorBase"
    anchor = UsdGeom.Xform.Define(stage, anchor_path)
    anchor_matrix = palm_matrix * cache.GetLocalToWorldTransform(hand.GetPrim()).GetInverse()
    anchor.MakeMatrixXform().Set(anchor_matrix)
    UsdPhysics.RigidBodyAPI.Apply(anchor.GetPrim())
    UsdPhysics.MassAPI.Apply(anchor.GetPrim()).CreateMassAttr(.5)
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    anchor.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    anchor.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    anchor.GetPrim().CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
    anchor.GetPrim().CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)

    fixed = UsdPhysics.FixedJoint.Define(stage, "/World/Hand/WristMotorFixed")
    fixed.CreateBody1Rel().SetTargets([anchor_path])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*map(float, palm_pos)))
    fixed.CreateLocalRot0Attr(Gf.Quatf(palm_quat))

    joint_path = "/World/Hand/" + WRIST_JOINT_NAME
    joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets([anchor_path])
    joint.CreateBody1Rel().SetTargets([palm_path])
    joint.CreateAxisAttr("X")
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    # Both bodies share the neutral orientation. Multiplying by its inverse
    # leaves a common world-aligned joint frame; q>0 rotates around world +X.
    joint.CreateLocalRot0Attr(Gf.Quatf(palm_quat.GetInverse()))
    joint.CreateLocalRot1Attr(Gf.Quatf(palm_quat.GetInverse()))
    joint.CreateLowerLimitAttr(float(np.rad2deg(-WRIST_LIMIT_RAD)))
    joint.CreateUpperLimitAttr(float(np.rad2deg(WRIST_LIMIT_RAD)))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(90.)
    drive.CreateDampingAttr(6.)
    drive.CreateMaxForceAttr(18.)
    drive.CreateTargetPositionAttr(0.)

    # Visible, unscored motor support. No collider intersects the swinging hand.
    stand = UsdGeom.Cylinder.Define(stage, "/World/WristStand")
    stand.CreateRadiusAttr(.023)
    stand.CreateHeightAttr(float(palm_pos[2] - .415))
    stand.CreateAxisAttr("Z")
    stand.AddTranslateOp().Set(Gf.Vec3d(float(palm_pos[0]), float(palm_pos[1]), float((palm_pos[2] + .415) / 2)))
    stand.CreateDisplayColorAttr([(0.14, .20, .27)])
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Camera"))
    center = palm_pos + [0., 0., .085]
    eye = center + [.34, -.55, .18]
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, center)), Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.CreateFocalLengthAttr(44.)
    stage.GetRootLayer().Save()
    spec["links"]["WristMotorBase"] = anchor_path
    spec.update(
        wrist_joint_name=WRIST_JOINT_NAME,
        wrist_joint_path=joint_path,
        wrist_limit_rad=WRIST_LIMIT_RAD,
        palm_path=palm_path,
        palm_neutral_quaternion_wxyz=neutral.tolist(),
        wrist_axis_world=[1., 0., 0.],
        wrist_origin_world_m=palm_pos.tolist(),
        camera_center=center.tolist(),
        control="23 physical joint drives: 22 finger DOFs plus one wrist-pitch hinge; no body-pose control",
        scope="AUTHORED_WRIST_HAND_SIGN_COMPONENT_NOT_SOURCE_RECONSTRUCTION",
    )
    return spec
