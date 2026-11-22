"""RGB cameras for recorded episodes: the robot's head camera and the scene cameras.

Import only after `SimulationApp` has started. The head camera is added to
the session layer under the G1's D435 mount (`torso_link/d435_link`, pitched
down toward the workspace), so it moves with the robot. Scene cameras
(`/World/Cameras/Overview`, `/World/Cameras/TopDown`) are authored in every
task scene.
"""
import math

import numpy as np

# Shared with the export's calibration (`calibration.py`), so the two cannot drift apart.
from ..calibration import HEAD_APERTURE_MM, HEAD_HFOV_DEG, HEAD_USD_ORIENT_WXYZ, camera_name
from ..calibration import HEAD_MOUNT_PRIM as HEAD_MOUNT
from ..calibration import SCENE_CAMERAS as SCENE

DEFAULT = ("head", "overview")


def _head_camera(stage, resolution):
    from pxr import Gf, UsdGeom
    path = f"{HEAD_MOUNT}/PrbHeadCamera"
    camera = UsdGeom.Camera.Define(stage, path)
    aperture = HEAD_APERTURE_MM
    camera.GetHorizontalApertureAttr().Set(aperture)
    camera.GetVerticalApertureAttr().Set(aperture * resolution[1] / resolution[0])
    camera.GetFocalLengthAttr().Set(aperture / 2 / math.tan(math.radians(HEAD_HFOV_DEG) / 2))
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.02, 20.0))
    # USD cameras look along -Z with +Y up; the mount looks along +X with +Z up.
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    xform.AddOrientOp().Set(Gf.Quatf(*HEAD_USD_ORIENT_WXYZ))
    return path


class CameraRig:
    """Render products with RGB annotators; `capture()` returns {name: HxWx3 uint8}."""

    def __init__(self, names=DEFAULT, resolution=(256, 256), render=None):
        import omni.replicator.core as rep
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        self.resolution = tuple(int(v) for v in resolution)
        self.render = render
        self.annotators, self.products = {}, []
        for name in names:
            if name == "head":
                path = _head_camera(stage, self.resolution)
            elif name in SCENE:
                path = SCENE[name]
            else:
                path = name
                name = camera_name(path)
            if not stage.GetPrimAtPath(path).IsValid():
                raise ValueError(f"No camera prim at {path}")
            product = rep.create.render_product(path, self.resolution)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            self.products.append(product)
            self.annotators[name] = annotator
        self.names = list(self.annotators)
        self.warm = False

    def capture(self):
        """Current frames. Annotators return the previous render, so render twice; the
        first capture also renders until the RTX pipeline delivers non-empty images."""
        if self.render is not None:
            for _ in range(2 if self.warm else 30):
                self.render()
            self.warm = True
        frames = {}
        for name, annotator in self.annotators.items():
            data = annotator.get_data()
            data = data.numpy() if hasattr(data, "numpy") else np.asarray(data)
            if data.ndim == 3 and data.shape[0] and data.shape[1]:
                frames[name] = np.ascontiguousarray(data[..., :3], dtype=np.uint8)
            else:
                frames[name] = np.zeros((self.resolution[1], self.resolution[0], 3), np.uint8)
        return frames
