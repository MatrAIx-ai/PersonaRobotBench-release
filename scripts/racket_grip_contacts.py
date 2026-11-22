"""Classify contact points against the scene's real grip/cap cylinder geometry.

The 1 mm envelope is the sum of the two 0.5 mm collision contact offsets. This
does not change the force/time/task thresholds and excludes the racket throat.
"""
import numpy as np


def grip_shapes(stage, body_path='/World/Objects/tennis_racket'):
    # Isaac exposes pxr only after SimulationApp starts. Keep point-only helpers
    # importable before startup and in ordinary numerical test environments.
    from pxr import UsdGeom
    cache = UsdGeom.XformCache()
    body = stage.GetPrimAtPath(body_path)
    body_inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body)).T)
    result = []
    for name in ['Grip', 'ButtCap']:
        prim = stage.GetPrimAtPath(body_path+'/'+name)
        if not prim or not prim.IsActive():
            continue
        body_from_shape = body_inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        common = dict(name=name, shape_from_body=np.linalg.inv(body_from_shape).tolist())
        if prim.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(prim)
            result.append(dict(common, kind='cylinder', radius_m=float(cylinder.GetRadiusAttr().Get()),
                               half_height_m=float(cylinder.GetHeightAttr().Get())/2,
                               axis=str(cylinder.GetAxisAttr().Get())))
        elif prim.IsA(UsdGeom.Mesh):
            from scipy.spatial import ConvexHull
            points = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            result.append(dict(common, kind='convexMesh', equations=ConvexHull(points).equations.tolist()))
        else:
            raise AssertionError('Unimplemented grip collider '+str(prim.GetPath()))
    assert result and result[0]['name'] == 'Grip'
    return result


def on_grip(points_in_body, shapes, tolerance=.001):
    result = np.zeros(len(points_in_body), dtype=bool)
    for shape in shapes:
        transform = np.array(shape['shape_from_body'])
        points = np.asarray(points_in_body) @ transform[:3, :3].T + transform[:3, 3]
        if shape.get('kind') == 'convexMesh':
            planes = np.array(shape['equations'])
            result |= np.all(points @ planes[:, :3].T + planes[:, 3] <= tolerance, axis=1)
            continue
        axis = 'XYZ'.index(shape['axis'])
        radial = np.linalg.norm(np.delete(points, axis, axis=1), axis=1)
        result |= ((radial <= shape['radius_m']+tolerance) &
                   (abs(points[:, axis]) <= shape['half_height_m']+tolerance))
    return result
