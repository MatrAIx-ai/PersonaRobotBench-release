"""Regression: a scene edit must not quietly alter an original motion anchor."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, Gf
from audit_source_scene_pose_integrity import audit


class ScenePoseIntegrityTests(unittest.TestCase):
    def test_single_anchor_scene_edit_is_detected_without_touching_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            motion = folder/'robot_motion.npz'
            np.savez(motion, target_times_seconds=[0., 1.25],
                     g1_link_names=['hand'], g1_positions_m=[[[0., 0., 1.]], [[.1, .2, 1.1]]],
                     g1_quaternions_wxyz=[[[1., 0., 0., 0.]], [[1., 0., 0., 0.]]])
            before = hashlib.sha256(motion.read_bytes()).hexdigest()
            scene = folder/'source_scene.usda'
            stage = Usd.Stage.CreateNew(str(scene))
            op = UsdGeom.Xform.Define(stage, '/World/Actors/g1/hand').AddTranslateOp()
            op.Set(Gf.Vec3d(0, 0, 1), 0)
            op.Set(Gf.Vec3d(.1, .2, 1.1), 30)
            stage.GetRootLayer().Save()
            case = {'number': 1, 'motion_path': str(motion), 'motion_sha256': before,
                    'fps': 24, 'source_timestamps_s': [0., 1.25], 'actors': ['g1'],
                    'actor_prim_paths': {'g1': {'hand': '/World/Actors/g1/hand'}}}
            (folder/'case.json').write_text(json.dumps(case))
            self.assertEqual(audit(scene)['status'], 'PASS')
            op.Set(Gf.Vec3d(.101, .2, 1.1), 30)
            stage.GetRootLayer().Save()
            self.assertEqual(audit(scene)['status'], 'FAIL')
            self.assertEqual(hashlib.sha256(motion.read_bytes()).hexdigest(), before)


if __name__ == '__main__':
    unittest.main()
