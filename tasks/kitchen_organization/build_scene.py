from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.persona_scene_builder import configure, build as _build, apply_reference
configure(Path(__file__).resolve().parent)


def damp_robot(root):
    """Damp the physical arm/waist response without changing position gains or force limits."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(Path(root) / "scenes/kitchen_organization_g1.usda"))
    damping = {"waist_": 2.0, "shoulder_": 1.5, "elbow_": 1.0, "wrist_": 0.5}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        drive = UsdPhysics.DriveAPI(prim, "angular")
        if drive:
            for part, value in damping.items():
                if part in prim.GetName():
                    drive.GetDampingAttr().Set(value)
                    break
    stage.GetRootLayer().Save()


def build(root):
    _build(root)
    damp_robot(root)


if __name__=="__main__": build(Path(__file__).resolve().parent)
