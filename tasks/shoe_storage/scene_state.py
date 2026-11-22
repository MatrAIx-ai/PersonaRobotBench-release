"""Read actual USD geometry and garment fold angles for previews and runtime."""
import math
from pxr import Gf, Usd, UsdGeom
from task_logic import CONFIG, rotation

def quat_list(quaternion):
    return [float(quaternion.GetReal()), *map(float,quaternion.GetImaginary())]

def local_corners(stage,path):
    prim = stage.GetPrimAtPath(path)
    transform_cache = UsdGeom.XformCache()
    inverse = transform_cache.GetLocalToWorldTransform(prim).GetInverse()
    points = []
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdGeom.Boundable):
            continue
        boundable = UsdGeom.Boundable(child)
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable,Usd.TimeCode.Default()) or boundable.GetExtentAttr().Get()
        if not extent:
            continue
        matrix = transform_cache.GetLocalToWorldTransform(child) * inverse
        for x in (extent[0][0],extent[1][0]):
            for y in (extent[0][1],extent[1][1]):
                for z in (extent[0][2],extent[1][2]):
                    points.append(list(matrix.Transform(Gf.Vec3d(x,y,z))))
    return points

def world_corners(points,position,quaternion):
    matrix = rotation(quaternion)
    return [[position[i]+sum(matrix[i][j]*p[j] for j in range(3)) for i in range(3)] for p in points]

def fold_angle(base_q,link_q,axis):
    parent,child = rotation(base_q),rotation(link_q)
    relative = [[sum(parent[k][i]*child[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return math.atan2(relative[0][2],relative[0][0]) if axis == "Y" else math.atan2(relative[2][1],relative[1][1])

def state_from_stage(stage):
    cache = UsdGeom.XformCache()
    state = {}
    for name,cfg in CONFIG["objects"].items():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(cfg["prim_path"]))
        pos,q = list(matrix.ExtractTranslation()),quat_list(matrix.ExtractRotationQuat())
        state[name] = {"position":pos,"orientation_wxyz":q}
        if cfg.get("fold_joints"):
            corners = world_corners(local_corners(stage,cfg["prim_path"]),pos,q)
            state[name]["fold_angles_rad"] = {}
            for key,joint_cfg in cfg["fold_joints"].items():
                link_matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(joint_cfg["link_path"]))
                link_pos,link_q = list(link_matrix.ExtractTranslation()),quat_list(link_matrix.ExtractRotationQuat())
                state[name]["fold_angles_rad"][key] = fold_angle(q,link_q,joint_cfg["axis"])
                corners.extend(world_corners(local_corners(stage,joint_cfg["link_path"]),link_pos,link_q))
            state[name]["world_corners"] = corners
    return state
