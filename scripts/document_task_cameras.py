"""Frame the retained document tasks using their initial and persona geometry.

The shared environment layer owns both cameras, so every layout uses the same
view. Bounds exclude room architecture and invisible/guide geometry, and include
instance proxies so the referenced G1's entire visible body is considered.
"""

import itertools
import json
import math
from pathlib import Path
import re

from pxr import Gf, Usd, UsdGeom

from scripts.task_registry import DOCUMENT_TASKS
from scripts.expansion_catalog import TASKS as EXPANSION_TASKS

DOCUMENT_FOLDERS = frozenset(folder for _, _, folder in DOCUMENT_TASKS + EXPANSION_TASKS)
HORIZONTAL_APERTURE = 36.0
ASPECT_RATIO = 1.6
PADDING = 1.10


def _architectural_path(path):
    parts = str(path).strip("/").lower().split("/")
    if len(parts) < 2 or parts[0] != "world":
        return False
    branch = parts[1]
    if branch in ("floor", "ground", "cameras", "lights", "ceiling", "meetingroomback"):
        return True
    # Match room architecture only at /World or inside its Background branch.
    # Object geometry such as /World/Objects/Cup/Body/Wall0 must stay in the fit.
    wall = r"(?:(?:corridor|room|rear|back|front|side)wall|wall)\d*"
    if re.fullmatch(wall, branch):
        return True
    return branch == "background" and any(
        part in ("floor", "ground", "ceiling") or re.fullmatch(wall, part)
        for part in parts[2:]
    )


def geometry_corners(scene_paths, *, exclude_paths=()):
    """Return the union of visible geometry bound corners across USD layouts."""
    corners = set()
    geometry_count = 0
    for path in scene_paths:
        stage = Usd.Stage.Open(str(path))
        if not stage or stage.GetCompositionErrors():
            raise ValueError(f"Cannot frame an invalid scene: {path}")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            prim_path = str(prim.GetPath())
            if (not prim.IsA(UsdGeom.Boundable) or _architectural_path(prim_path)
                    or any(prim_path == path or prim_path.startswith(path + "/") for path in exclude_paths)):
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if imageable.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bounds.IsEmpty():
                continue
            lower, upper = bounds.GetMin(), bounds.GetMax()
            if not all(math.isfinite(float(value)) for value in (*lower, *upper)):
                raise ValueError(f"Invalid geometry bound: {path}: {prim.GetPath()}")
            corners.update(tuple(float(value) for value in point)
                           for point in itertools.product(*zip(lower, upper)))
            geometry_count += 1
    if not corners:
        raise ValueError("No visible task or robot geometry was available for camera framing")
    return [Gf.Vec3d(*point) for point in sorted(corners)], geometry_count


def _normalized(vector):
    result = Gf.Vec3d(vector)
    length = result.Normalize()
    if length < 1e-8:
        raise ValueError("A camera direction must have nonzero length")
    return result


def _camera(points, center, forward, up, focal_length):
    """Perspective fit along a fixed view direction, including depth variation."""
    forward = _normalized(forward)
    right = _normalized(Gf.Cross(forward, up))
    up = _normalized(Gf.Cross(right, forward))
    horizontal_tan = HORIZONTAL_APERTURE / (2 * focal_length)
    vertical_tan = horizontal_tan / ASPECT_RATIO
    distance = 0.3
    for point in points:
        relative = point - center
        depth = Gf.Dot(relative, forward)
        distance = max(distance,
                       PADDING * abs(Gf.Dot(relative, right)) / horizontal_tan - depth,
                       PADDING * abs(Gf.Dot(relative, up)) / vertical_tan - depth,
                       0.3 - depth)
    eye = center - forward * distance
    matrix = Gf.Matrix4d().SetLookAt(eye, center, up).GetInverse()
    inverse = matrix.GetInverse()
    # Validate the actual USD camera convention (-Z forward), not just the fit
    # formula, to catch transform/sign errors before saving any camera changes.
    max_fraction = 0.0
    for point in points:
        local = inverse.Transform(point)
        depth = -local[2]
        if depth <= 0:
            raise ValueError("Camera fitting put visible geometry behind the camera")
        max_fraction = max(max_fraction, abs(local[0]) / (depth * horizontal_tan),
                           abs(local[1]) / (depth * vertical_tan))
    if max_fraction > 1.0 / PADDING + 1e-6:
        raise ValueError(f"Fitted camera does not contain its geometry bounds: {max_fraction}")
    return {"matrix": matrix, "position": list(eye), "target": list(center),
            "focal_length": focal_length, "distance": distance,
            "maximum_frame_fraction": max_fraction,
            "framing": "initial_and_all_persona_visible_geometry"}


def _below_canopy_camera(points, roof_bottom):
    """Widen the lens below a physical canopy instead of looking through it."""
    lower = Gf.Vec3d(*(min(point[axis] for point in points) for axis in range(3)))
    upper = Gf.Vec3d(*(max(point[axis] for point in points) for axis in range(3)))
    center = (lower + upper) / 2
    elevation = roof_bottom - .10
    if elevation <= upper[2] + .30:
        raise ValueError("The masonry canopy leaves insufficient clearance for a camera above task geometry")
    horizontal_tan = max(
        max(PADDING * abs(point[0] - center[0]) / (elevation - point[2]),
            ASPECT_RATIO * PADDING * abs(point[1] - center[1]) / (elevation - point[2]))
        for point in points
    )
    focal_length = HORIZONTAL_APERTURE / (2 * horizontal_tan)
    fit = _camera(points, center, Gf.Vec3d(0, 0, -1), Gf.Vec3d(0, 1, 0), focal_length)
    if abs(fit["position"][2] - elevation) > 1e-6:
        raise ValueError("The below-canopy camera did not preserve its required elevation")
    fit.update({"framing": "below_physical_shelter_roof_initial_and_all_persona_task_and_robot_geometry",
                "excluded_geometry": ["/World/Furniture/ShelterRoof"],
                "shelter_roof_bottom_z": roof_bottom, "roof_clearance_m": .10})
    return fit


def fit_document_task_cameras(root, environment_stage=None, *, write=True):
    """Fit and optionally save document-task cameras; leave historical tasks alone.

    ``write=False`` reads existing scenes and checks every bound against each
    proposed frustum without changing any source USD or configuration file.
    """
    root = Path(root)
    if root.name not in DOCUMENT_FOLDERS:
        return None
    config = json.loads((root / "config/task.json").read_text())
    personas = json.loads((root / "config/personas.json").read_text())
    scene_paths = [root / "scenes" / (config["scene_name"] + "_g1.usda")]
    scene_paths.extend(root / "scenes" / f"goal_{persona}.usda" for persona in personas)
    points, geometry_count = geometry_corners(scene_paths)
    lower = Gf.Vec3d(*(min(point[axis] for point in points) for axis in range(3)))
    upper = Gf.Vec3d(*(max(point[axis] for point in points) for axis in range(3)))
    center = (lower + upper) / 2
    preview = config["preview_camera"]
    forward = Gf.Vec3d(*preview["target"]) - Gf.Vec3d(*preview["position"])
    focal_length = float(preview.get("focal_length_mm", 26))
    if focal_length <= 0:
        raise ValueError("Camera focal length must be positive")
    cameras = {
        "Overview": _camera(points, center, forward, Gf.Vec3d(0, 0, 1), focal_length),
        "TopDown": _camera(points, center, Gf.Vec3d(0, 0, -1), Gf.Vec3d(0, 1, 0), 35.0),
    }
    if root.name == "masonry_workbench":
        roof = next((item for item in config["furniture"] if item.get("name") == "ShelterRoof"), None)
        if roof is not None:
            roof_bottom = roof["position"][2] - roof["size"][2] / 2
            task_points, _ = geometry_corners(scene_paths, exclude_paths=("/World/Furniture/ShelterRoof",))
            cameras["TopDown"] = _below_canopy_camera(task_points, roof_bottom)
    if write:
        stage = environment_stage or Usd.Stage.Open(str(root / "scenes" / (config["scene_name"] + ".usda")))
        stage.SetEditTarget(stage.GetRootLayer())
        for name, fit in cameras.items():
            camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/" + name))
            if not camera:
                raise ValueError(f"Missing environment camera: {name}")
            camera.MakeMatrixXform().Set(fit["matrix"])
            camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
            camera.CreateFocalLengthAttr(fit["focal_length"])
            camera.CreateHorizontalApertureAttr(HORIZONTAL_APERTURE)
            camera.CreateVerticalApertureAttr(HORIZONTAL_APERTURE / ASPECT_RATIO)
            camera.CreateHorizontalApertureOffsetAttr(0.0)
            camera.CreateVerticalApertureOffsetAttr(0.0)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.01, max(100, fit["distance"] * 4)))
            camera.CreateFocusDistanceAttr(fit["distance"])
            camera.GetPrim().SetCustomDataByKey("framing", fit["framing"])
            if fit.get("excluded_geometry"):
                camera.GetPrim().SetCustomDataByKey("framingExcludedGeometry", ",".join(fit["excluded_geometry"]))
                camera.GetPrim().SetCustomDataByKey("framingRoofClearanceM", fit["roof_clearance_m"])
        stage.GetRootLayer().Save()
    return {"task": root.name, "geometry_bounds_count": geometry_count, "unique_corners": len(points),
            "bounds_min": list(lower), "bounds_max": list(upper), "aspect_ratio": ASPECT_RATIO,
            "padding": PADDING,
            "cameras": {name: {key: value for key, value in fit.items() if key != "matrix"}
                        for name, fit in cameras.items()}}
