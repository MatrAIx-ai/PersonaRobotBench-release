"""Add shared static task props without changing source robot trajectories."""
import json
from pathlib import Path
import numpy as np
from pxr import Gf,Usd,UsdGeom,UsdPhysics
from scipy.spatial.transform import Rotation


def task_model_alignment(arrays,spec):
    """One coordinate mapping shared by visual review and scene diagnostics."""
    pelvis=arrays['g1_link_names'].tolist().index('pelvis')
    position=np.asarray(arrays['g1_positions_m'][0,pelvis],float)
    q=np.asarray(arrays['g1_quaternions_wxyz'][0,pelvis],float)
    rotation=Rotation.from_quat([*q[1:],q[0]]).as_matrix()
    yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))
    alignment=np.eye(4);alignment[:3,:3]=Rotation.from_euler('z',yaw).as_matrix()
    alignment[:3,3]=position-alignment[:3,:3]@np.asarray(spec['canonical_root_position_m'])
    return alignment


def add_task_model_overlay(stage,arrays,folder):
    folder=Path(folder).resolve(strict=True)
    spec=json.loads((folder/'scene.json').read_text(encoding='utf-8'))
    alignment=task_model_alignment(arrays,spec)
    for name in ['Objects','Supports']:
        prop=UsdGeom.Xform.Define(stage,'/World/Task'+name)
        prop.GetPrim().GetReferences().AddReference(str(folder/'initial.usda'),'/World/'+name)
        prop.MakeMatrixXform().Set(Gf.Matrix4d(alignment.T.tolist()))
        for prim in Usd.PrimRange(prop.GetPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    task_stage=Usd.Stage.Open(str(folder/'initial.usda'))
    material=task_stage.GetPrimAtPath('/World/MaterialParticles')
    if material:
        # Source review is kinematic: copy the initial visible particle
        # geometry only, without attaching a PBD system to source trajectories.
        parent=UsdGeom.Xform.Define(stage,'/World/TaskMaterials')
        parent.MakeMatrixXform().Set(Gf.Matrix4d(alignment.T.tolist()))
        source=UsdGeom.Points(material);points=UsdGeom.Points.Define(stage,'/World/TaskMaterials/Particles')
        points.CreatePointsAttr(source.GetPointsAttr().Get())
        points.CreateWidthsAttr(source.GetWidthsAttr().Get())
        points.CreateDisplayColorAttr(source.GetDisplayColorAttr().Get())
    source_camera=UsdGeom.Camera(task_stage.GetPrimAtPath('/World/Camera'))
    matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(source_camera.GetPrim())).T
    camera=UsdGeom.Camera.Define(stage,'/World/Camera')
    camera.MakeMatrixXform().Set(Gf.Matrix4d((alignment@matrix).T.tolist()))
    camera.GetFocalLengthAttr().Set(source_camera.GetFocalLengthAttr().Get())
    assert stage.GetPrimAtPath('/World/TaskObjects')
    errors=stage.GetCompositionErrors() if hasattr(stage,'GetCompositionErrors') else [e for p in stage.TraverseAll() for e in p.GetPrimIndex().localErrors]
    assert not errors,[str(e) for e in errors]
    return spec
