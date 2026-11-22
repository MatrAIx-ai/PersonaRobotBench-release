"""Signed sphere/convex geometry and surface normals; no physical success claim."""
import itertools
import numpy as np
import coal
from convex_signed_distance_coal import convex


def query(shape, pose, radius, center):
    request=coal.DistanceRequest()
    request.enable_signed_distance=True
    request.enable_nearest_points=True
    request.gjk_tolerance=1e-9
    request.epa_tolerance=1e-9
    result=coal.DistanceResult()
    gap=float(coal.distance(shape,coal.Transform3s(pose[:3,:3],pose[:3,3]),
                            coal.Sphere(float(radius)),coal.Transform3s(np.eye(3),np.asarray(center)),request,result))
    point=np.asarray(result.getNearestPoint1()).copy()
    delta=np.asarray(center)-point
    length=float(np.linalg.norm(delta))
    normal=delta/length if length>1e-10 else np.asarray(result.normal).copy()
    assert np.isfinite(gap) and np.isfinite(point).all() and np.isfinite(normal).all()
    return gap,normal,point


def analytic_controls():
    """Analytic separation, edge distance, penetration and rigid-transform controls."""
    from scipy.spatial.transform import Rotation
    vertices=np.array(list(itertools.product((-.05,.05),repeat=3)))
    box=convex(vertices)
    cases=[([.3,0,0],.15),([0,-.3,0],.15),([0,0,.3],.15),
           ([.2,.2,0],np.sqrt(.15**2+.15**2)-.1),([.1,0,0],-.05),([0,0,0],-.15)]
    rows=[]
    for transformed in (False,True):
        pose=np.eye(4)
        if transformed:
            pose[:3,:3]=Rotation.from_rotvec([.3,-.7,.2]).as_matrix()
            pose[:3,3]=[.4,-.6,.8]
        for center,expected in cases:
            center=np.asarray(center)
            world=pose[:3,:3]@center+pose[:3,3]
            gap,normal,point=query(box,pose,.1,world)
            error=abs(gap-expected)
            assert error<1e-6,(gap,expected)
            if expected>0:
                assert abs(np.linalg.norm(world-point)-(.1+gap))<1e-6
                assert np.dot(normal,world-point)>0
            rows.append({'rigid_transform':transformed,'expected_gap_m':float(expected),
                         'observed_gap_m':gap,'absolute_error_m':error})
    return rows
