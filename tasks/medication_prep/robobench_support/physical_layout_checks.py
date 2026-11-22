"""Offline physical-consistency checks on authored USD layouts (no simulator required).

Used by the medical-suite task validators.  From the actual USD collision geometry it
checks that each movable object's collision bounds match its config footprint, that every
movable object in the initial and reference layouts rests on a static surface without
penetrating static colliders or other objects, and that the G1 rest pose does not
intersect task furniture.  These are geometric checks, not a physics rollout.
"""
from pxr import Gf, Usd, UsdGeom, UsdPhysics

PENETRATION_TOL = 5e-4      # metres: allowed overlap between touching boxes
SUPPORT_GAP_TOL = 1.5e-3    # metres: largest gap between an object bottom and its support
ROBOT_TOL = 5e-3            # metres: rest-pose robot boxes are coarse


def _corners(rng):
    lo, hi = rng.GetMin(), rng.GetMax()
    return [Gf.Vec3d(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def _extent(prim):
    boundable = UsdGeom.Boundable(prim)
    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default()) or boundable.GetExtentAttr().Get()
    if not extent:
        return None
    return Gf.Range3d(Gf.Vec3d(*extent[0]), Gf.Vec3d(*extent[1]))


def _box(points):
    return ([min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)])


def collision_boxes(stage, root, cache, relative_to=None, instance_proxies=False):
    """Axis-aligned boxes of every collision prim below root, in world or root-local frame."""
    inverse = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(relative_to)).GetInverse() if relative_to else None
    predicate = Usd.TraverseInstanceProxies() if instance_proxies else Usd.PrimDefaultPredicate
    boxes = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), predicate):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.IsA(UsdGeom.Boundable):
            continue
        rng = _extent(prim)
        if rng is None:
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        if inverse is not None:
            matrix = matrix * inverse
        boxes[str(prim.GetPath())] = _box([matrix.Transform(c) for c in _corners(rng)])
    return boxes


def penetration(a, b):
    """Smallest axis overlap of two boxes (<= 0 when they are separated or only touch)."""
    return min(min(a[1][i], b[1][i]) - max(a[0][i], b[0][i]) for i in range(3))


def static_colliders(stage, cache, movable_paths):
    skip = tuple(p + "/" for p in movable_paths) + ("/World/Robot/",)
    boxes = collision_boxes(stage, "/World", cache)
    return {path: box for path, box in boxes.items() if not path.startswith(skip) and path != "/World/Robot"}


def config_box(cfg):
    size, offset = cfg["size"], cfg.get("bounds_offset", [0, 0, 0])
    return ([offset[i] - size[i]/2 for i in range(3)], [offset[i] + size[i]/2 for i in range(3)])


def bounds_match(stage, config, tolerance=1.5e-3):
    """Per object: config size/bounds_offset versus its authored collision geometry."""
    cache = UsdGeom.XformCache()
    result = {}
    for name, cfg in config["objects"].items():
        boxes = collision_boxes(stage, cfg["prim_path"], cache, relative_to=cfg["prim_path"])
        actual = _box([c for box in boxes.values() for c in box])
        expected = config_box(cfg)
        result[name] = max(abs(actual[k][i] - expected[k][i]) for k in range(2) for i in range(3)) <= tolerance
    return result


def layout_report(stage, config):
    """Support and clearance of every movable object in one composed layout."""
    cache = UsdGeom.XformCache()
    movable = {name: cfg["prim_path"] for name, cfg in config["objects"].items()}
    statics = static_colliders(stage, cache, list(movable.values()))
    objects = {name: collision_boxes(stage, path, cache) for name, path in movable.items()}
    report = {}
    for name, parts in objects.items():
        union = _box([c for box in parts.values() for c in box])
        bottom = union[0][2]
        cx, cy = (union[0][0]+union[1][0])/2, (union[0][1]+union[1][1])/2
        supported = any(abs(box[1][2]-bottom) <= SUPPORT_GAP_TOL and box[0][0]-1e-3 <= cx <= box[1][0]+1e-3
                        and box[0][1]-1e-3 <= cy <= box[1][1]+1e-3 for box in statics.values())
        worst_static = max((penetration(part, box) for part in parts.values() for box in statics.values()), default=-1)
        worst_object = max((penetration(part, other) for other_name, other_parts in objects.items() if other_name != name
                            for part in parts.values() for other in other_parts.values()), default=-1)
        report[name] = {"supported": supported, "static_clearance": worst_static <= PENETRATION_TOL,
                        "object_clearance": worst_object <= PENETRATION_TOL,
                        "max_static_penetration_m": max(worst_static, 0.0), "max_object_penetration_m": max(worst_object, 0.0)}
    return report


def robot_clearance(stage, config):
    """G1 rest-pose collision boxes versus static furniture (floor excluded) and movable objects."""
    cache = UsdGeom.XformCache()
    movable = [cfg["prim_path"] for cfg in config["objects"].values()]
    statics = {p: b for p, b in static_colliders(stage, cache, movable).items() if not p.startswith("/World/Floor")}
    for path in movable:
        statics.update(collision_boxes(stage, path, cache))
    robot = collision_boxes(stage, "/World/Robot", cache, instance_proxies=True)
    worst = max((penetration(r, s) for r in robot.values() for s in statics.values()), default=-1)
    return {"robot_collision_boxes": len(robot), "clear": len(robot) > 0 and worst <= ROBOT_TOL, "max_penetration_m": max(worst, 0.0)}
