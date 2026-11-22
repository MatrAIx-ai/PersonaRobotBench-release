"""Regenerate common initial and explicitly labelled reference USD scenes."""
from pathlib import Path
import math
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.behavior_task_scene import BehaviorBuilder
from pxr import Gf, Sdf, UsdGeom, UsdPhysics


class TreeDrawingBuilder(BehaviorBuilder):
    def scene(self, unused=None):
        super().scene(unused)
        # The pen is reset between episodes by the native backend. Recompute
        # contacts rather than carrying its previous barrel contact manifold.
        self.stage.GetPrimAtPath("/World/PhysicsScene").CreateAttribute(
            "physxScene:collisionSystem", Sdf.ValueTypeNames.Token).Set("SAT")

    def make_object(self, name, config):
        super().make_object(name, config)
        if name == "pen":
            # Keep the combined contact envelope below the 3 mm initial gap.
            for part in ("Barrel", "Tip"):
                self.stage.GetPrimAtPath(config["prim_path"] + "/" + part).GetAttribute(
                    "physxCollision:contactOffset").Set(0.0005)
            # A six-sided proxy gives the thin barrel a stable resting face.
            # Keep the rendered barrel and the cone's actual writing contact.
            barrel = self.stage.GetPrimAtPath(config["prim_path"] + "/Barrel")
            barrel.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(
                [schema for schema in barrel.GetAppliedSchemas() if schema != "PhysicsCollisionAPI"]))
            proxy = UsdGeom.Mesh.Define(self.stage, config["prim_path"] + "/BarrelCollider")
            points = [Gf.Vec3f(0.007 * math.cos(i * math.pi / 3), y,
                              0.007 * math.sin(i * math.pi / 3))
                      for y in (-0.08, 0.08) for i in range(6)]
            faces = [list(reversed(range(6))), list(range(6, 12))]
            faces += [[i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6] for i in range(6)]
            proxy.CreatePointsAttr(points)
            proxy.CreateFaceVertexCountsAttr([len(face) for face in faces])
            proxy.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
            proxy.CreateSubdivisionSchemeAttr("none")
            proxy.CreateVisibilityAttr("invisible")
            self.finish(proxy, "black", collision=True)
            UsdPhysics.MeshCollisionAPI.Apply(proxy.GetPrim()).CreateApproximationAttr("convexHull")
            proxy.GetPrim().GetAttribute("physxCollision:contactOffset").Set(0.0005)


builder = TreeDrawingBuilder(Path(__file__).resolve().parent)
apply_reference = builder.apply_reference
if __name__ == "__main__":
    builder.build(builder.scene)
