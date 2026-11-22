"""Build the physical task scene, G1 composition, and identical endpoint previews."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.transfer_task_scene import TransferBuilder
from pxr import Sdf, Usd, UsdPhysics, UsdShade


class CupGraspBuilder(TransferBuilder):
    def build(self):
        super().build()
        # Author skins before World.reset creates PhysX shapes. A runtime edit
        # arrives after the initial thin-wall contact manifold was established.
        for filename, paths in (
            ("cup_grasp.usda", self.config["contact_colliders"]),
            ("cup_grasp_g1.usda", self.config["gripper_colliders"]),
        ):
            stage = Usd.Stage.Open(str(self.out / filename))
            pads = None
            cup_body = None
            if filename.endswith("_g1.usda"):
                # Specify finger-pad friction instead of relying on the asset's
                # render material and PhysX's unspecified fallback material.
                pads = UsdShade.Material.Define(stage, "/World/Looks/FingerPadContact")
                material = UsdPhysics.MaterialAPI.Apply(pads.GetPrim())
                material.CreateStaticFrictionAttr(1.4)
                material.CreateDynamicFrictionAttr(1.2)
                material.CreateRestitutionAttr(0.)
            else:
                # The glazed body can slide into a balanced pinch during closure;
                # the handle keeps its higher-friction finger-pad pairing.
                cup_body = UsdShade.Material.Define(stage, "/World/Looks/CupBodyContact")
                material = UsdPhysics.MaterialAPI.Apply(cup_body.GetPrim())
                material.CreateStaticFrictionAttr(.7)
                material.CreateDynamicFrictionAttr(.55)
                material.CreateRestitutionAttr(0.)
                cup_body.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
                cup_body.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("min")
            for path in paths:
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.IsValid():
                    raise RuntimeError(f"Missing cup or finger collider: {path}")
                while prim.IsInstanceProxy():
                    ancestor = prim.GetParent()
                    while not ancestor.IsInstance():
                        ancestor = ancestor.GetParent()
                    ancestor.SetInstanceable(False)
                    prim = stage.GetPrimAtPath(path)
                prim.AddAppliedSchema("PhysxCollisionAPI")
                prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001)
                prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
                if pads:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(pads, materialPurpose="physics")
                elif self.config["contact_colliders"][path]["region"] == "body":
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(cup_body, materialPurpose="physics")
            stage.GetRootLayer().Save()


builder = CupGraspBuilder(Path(__file__).resolve().parent)

def apply_reference(stage, persona):
    builder.apply_reference(stage, persona)

if __name__ == "__main__":
    builder.build()
