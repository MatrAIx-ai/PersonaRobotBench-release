"""Small, deterministic USD mesh helpers for authored scene geometry (meters)."""
import math
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade


def finish(stage, shape, material, collision=False):
    prim = shape.GetPrim()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        UsdShade.Material(stage.GetPrimAtPath('/World/Looks/' + material)))
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema('PhysxCollisionAPI')
        prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.002)
        prim.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath('/World/Looks/Contact')), materialPurpose='physics')
    return shape


def mesh(stage, path, points, faces, material, collision=False):
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    shape.CreateFaceVertexCountsAttr([len(f) for f in faces])
    shape.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    shape.CreateSubdivisionSchemeAttr('none')
    shape.CreateExtentAttr([Gf.Vec3f(*(min(p[i] for p in points) for i in range(3))),
                            Gf.Vec3f(*(max(p[i] for p in points) for i in range(3)))])
    return finish(stage, shape, material, collision)


def rounded_outline(width, depth, radius, samples=10):
    r = min(radius, width / 2, depth / 2)
    points = []
    for cx, cy, start in ((width/2-r, depth/2-r, 0), (-width/2+r, depth/2-r, 90),
                          (-width/2+r, -depth/2+r, 180), (width/2-r, -depth/2+r, 270)):
        for i in range(samples + 1):
            a = math.radians(start + 90*i/samples)
            points.append((cx+r*math.cos(a), cy+r*math.sin(a)))
    return points


def loft(stage, path, rings, material, cap=False, collision=False):
    n = len(rings[0])
    points = [p for ring in rings for p in ring]
    faces = []
    for k in range(len(rings)-1):
        for i in range(n):
            j = (i+1) % n
            faces.append((k*n+i, k*n+j, (k+1)*n+j, (k+1)*n+i))
    if cap:
        faces.extend((tuple(reversed(range(n))), tuple((len(rings)-1)*n+i for i in range(n))))
    return mesh(stage, path, points, faces, material, collision)


def rounded_box(stage, path, pos, size, material, radius=.012, bevel=.003, collision=False):
    w, d, h = size
    b = min(bevel, h*.45, w*.2, d*.2, radius*.8)
    rings = []
    for inset, z in ((b, -h/2), (0, -h/2+b), (0, h/2-b), (b, h/2)):
        rings.append([(x+pos[0], y+pos[1], z+pos[2])
                      for x, y in rounded_outline(w-2*inset, d-2*inset, max(.0001, radius-inset))])
    shape = loft(stage, path, rings, material, cap=True, collision=collision)
    if collision:
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
    return shape


def sphere(stage, path, pos, radius, material):
    shape = UsdGeom.Sphere.Define(stage, path)
    shape.CreateRadiusAttr(radius)
    shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return finish(stage, shape, material)


def rod(stage, path, start, end, radius, material, collision=False):
    direction = Gf.Vec3d(*end) - Gf.Vec3d(*start)
    shape = UsdGeom.Cylinder.Define(stage, path)
    shape.CreateRadiusAttr(radius)
    shape.CreateHeightAttr(direction.GetLength())
    shape.CreateAxisAttr('Z')
    shape.AddTranslateOp().Set((Gf.Vec3d(*start)+Gf.Vec3d(*end))/2)
    shape.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), direction.GetNormalized()).GetQuat()))
    return finish(stage, shape, material, collision)


def tube(stage, path, points, radius, material, closed=False, sides=8):
    """Swept round piping, cables, garment seams, and zipper outlines."""
    p = [Gf.Vec3d(*v) for v in points]
    rings = []
    for i, center in enumerate(p):
        previous = p[(i-1) % len(p)] if closed or i else p[0]
        following = p[(i+1) % len(p)] if closed or i < len(p)-1 else p[-1]
        tangent = (following-previous).GetNormalized()
        ref = Gf.Vec3d(0, 0, 1) if abs(tangent[2]) < .9 else Gf.Vec3d(0, 1, 0)
        u = Gf.Cross(tangent, ref).GetNormalized()
        v = Gf.Cross(tangent, u)
        rings.append([tuple(center+radius*(u*math.cos(2*math.pi*j/sides)+v*math.sin(2*math.pi*j/sides)))
                      for j in range(sides)])
    if closed:
        rings.append(rings[0])
    return loft(stage, path, rings, material, cap=not closed)


def outline_tube(stage, path, pos, size, corner, radius, material):
    return tube(stage, path, [(x+pos[0], y+pos[1], pos[2])
                             for x, y in rounded_outline(size[0], size[1], corner)], radius, material, True)


def triangulate(poly):
    """Ear clipping preserves concave necklines and the gap between trouser legs."""
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    ids = list(range(len(poly)))
    if sum(poly[i][0]*poly[(i+1)%len(poly)][1]-poly[(i+1)%len(poly)][0]*poly[i][1]
           for i in ids) < 0:
        ids.reverse()
    triangles = []
    while len(ids) > 3:
        for j, b in enumerate(ids):
            a, c = ids[j-1], ids[(j+1)%len(ids)]
            if cross(poly[a], poly[b], poly[c]) <= 1e-12:
                continue
            if any(all(v >= -1e-12 for v in (cross(poly[a], poly[b], poly[k]),
                     cross(poly[b], poly[c], poly[k]), cross(poly[c], poly[a], poly[k])))
                   for k in ids if k not in (a, b, c)):
                continue
            triangles.append((a, b, c))
            del ids[j]
            break
        else:
            raise ValueError('Unable to triangulate garment outline')
    return triangles + [tuple(ids)]


def garment(stage, path, outline, size, material):
    """A thin, soft-edged garment silhouette with a matching convex collision hull."""
    w, d, h = size
    poly = [(x*w, y*d) for x, y in outline]
    if sum(poly[i][0]*poly[(i+1)%len(poly)][1]-poly[(i+1)%len(poly)][0]*poly[i][1]
           for i in range(len(poly))) < 0:
        poly.reverse()
    n = len(poly)
    rings = [[(x*s, y*s, z) for x, y in poly]
             for s, z in ((.96, -h/2), (1, -h*.2), (1, h*.2), (.96, h/2))]
    points = [p for ring in rings for p in ring]
    faces = [(k*n+i, k*n+(i+1)%n, (k+1)*n+(i+1)%n, (k+1)*n+i)
             for k in range(3) for i in range(n)]
    tris = triangulate(poly)
    faces += [tuple(reversed(t)) for t in tris] + [tuple(3*n+i for i in t) for t in tris]
    shape = mesh(stage, path, points, faces, material, True)
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
    return shape
