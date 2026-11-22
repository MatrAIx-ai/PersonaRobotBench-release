"""Session-layer contact reporting and documented G1 drive settings.

Run before physics initialization. No geometry, friction, mass, effort limit,
task-object pose is changed here. Self collision is explicitly enabled on the
active articulation root. Furnished visuals receive static colliders.
"""
import json
from pathlib import Path


def configure_stage(stage):
    from pxr import Usd, UsdPhysics, UsdGeom, PhysxSchema
    settings=json.loads((Path(__file__).resolve().parents[1]/'config/physical_execution.json').read_text())
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or prim.GetPath() == '/World/Robot/pelvis':
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(True)
        if str(prim.GetPath()).startswith('/World/HomeSet/') and prim.IsA(UsdGeom.Gprim):
            # The floor finish is coplanar decoration over the original floor;
            # the distant garden is an image, not a physical room surface.
            if prim.GetName() not in ('OakFloor', 'GardenThroughWindow'):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                if prim.IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('none')
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        if prim.IsA(UsdPhysics.RevoluteJoint) and str(prim.GetPath()).startswith('/World/Robot/'):
            drive=UsdPhysics.DriveAPI(prim,'angular')
            if drive:
                group='finger' if 'hand' in prim.GetName() else 'wrist' if 'wrist' in prim.GetName() else 'body'
                gains=settings['drive_tuning'][group]
                drive.GetStiffnessAttr().Set(gains['stiffness'])
                drive.GetDampingAttr().Set(gains['damping'])
