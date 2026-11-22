"""Read hook and tool poses from an opened USD stage."""
from pxr import UsdGeom
from task_logic import CONFIG


def quat_list(quaternion):
    return [float(quaternion.GetReal()), *map(float, quaternion.GetImaginary())]


def state_from_stage(stage):
    cache = UsdGeom.XformCache()
    state = {}
    for name, cfg in CONFIG["objects"].items():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cfg["prim_path"]))
        state[name] = {
            "position": list(matrix.ExtractTranslation()),
            "orientation_wxyz": quat_list(matrix.ExtractRotationQuat()),
        }
    return state
