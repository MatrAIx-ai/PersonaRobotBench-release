"""Read object poses from the composed USD stage."""
from pxr import UsdGeom
from task_logic import CONFIG


def state_from_stage(stage):
    cache = UsdGeom.XformCache()
    state = {}
    for name, cfg in CONFIG['objects'].items():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cfg['prim_path']))
        q = matrix.ExtractRotationQuat()
        state[name] = {'position': list(matrix.ExtractTranslation()),
                       'orientation_wxyz': [float(q.GetReal()), *map(float, q.GetImaginary())]}
    return state
