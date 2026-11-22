"""Full convex GJK/EPA signed distances, including edge/edge intersections."""
import numpy as np
from scipy.spatial import ConvexHull
import coal

def convex(vertices):
    vertices=np.asarray(vertices,dtype=float)
    assert vertices.ndim==2 and vertices.shape[1]==3 and np.isfinite(vertices).all()
    # Coal's support search walks vertex adjacency. Interior/duplicate vertices
    # absent from the hull faces are isolated and can yield order-dependent
    # distances. Give Coal only hull vertices, then recompute face indices.
    vertices=vertices[ConvexHull(vertices).vertices]
    hull=ConvexHull(vertices)
    points=coal.StdVec_Vec3s();faces=coal.StdVec_Triangle()
    for v in vertices:points.append(v)
    for triangle,equation in zip(hull.simplices,hull.equations):
        a,b,c=map(int,triangle)
        if np.dot(np.cross(vertices[b]-vertices[a],vertices[c]-vertices[a]),equation[:3])<0:b,c=c,b
        faces.append(coal.Triangle(a,b,c))
    return coal.Convex(points,faces)

def distance(first,first_pose,second,second_pose):
    request=coal.DistanceRequest();request.enable_signed_distance=True
    result=coal.DistanceResult()
    a=coal.Transform3s(np.asarray(first_pose[:3,:3]),np.asarray(first_pose[:3,3]))
    b=coal.Transform3s(np.asarray(second_pose[:3,:3]),np.asarray(second_pose[:3,3]))
    value=float(coal.distance(first,a,second,b,request,result))
    assert np.isfinite(value),'Missing convex distance must not count as separation'
    return value
