"""Upgrade authored environment materials without modifying task source scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from hd_materials import ASSETS, upgrade_material, box_uv_mesh


def upgrade(paths):
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade
    records = []
    for path in paths:
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        layer = Sdf.Layer.FindOrOpen(str(path))
        stage = Usd.Stage.Open(layer, load=Usd.Stage.LoadNone)
        stage.SetEditTarget(layer)
        materials, boxes = [], 0
        for prim in list(stage.Traverse()):
            if not layer.GetPrimAtPath(prim.GetPath()):
                continue
            if prim.IsA(UsdShade.Material) and str(prim.GetPath()).startswith("/World/HomeLooks/"):
                texture = stage.GetPrimAtPath(str(prim.GetPath()) + "/Texture")
                value = texture.GetAttribute("inputs:file").Get() if texture else None
                if value:
                    filename = Path(value.path).name
                    asset = ASSETS.get(filename)
                    if asset is None:
                        asset = next((a for a in ASSETS.values() if filename == a + "_diff_4k.jpg"), None)
                    if asset and upgrade_material(stage, str(prim.GetPath()), asset):
                        materials.append(str(prim.GetPath()))
            converted_box = (prim.IsA(UsdGeom.Mesh) and prim.GetAttribute("size")
                             and list(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []) == [4] * 6)
            if (prim.IsA(UsdGeom.Cube) or converted_box) and str(prim.GetPath()).startswith("/World/HomeSet/"):
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if material and str(material.GetPath()).endswith(("/OakJoinery", "/Quartz", "/OakFloor", "/ConcreteFloor", "/OakCabinets", "/QuartzCounter")):
                    box_uv_mesh(stage, prim)
                    boxes += 1
            if prim.IsA(UsdLux.DomeLight):
                attribute = prim.GetAttribute("inputs:texture:file")
                value = attribute.Get()
                if value and Path(value.path).name == "residential_garden_1k.hdr":
                    attribute.Set(Sdf.AssetPath("textures/hd/residential_garden_4k.hdr"))
            if prim.IsA(UsdGeom.Camera) and str(prim.GetPath()) == "/World/Cameras/Overview":
                camera = UsdGeom.Camera(prim)
                # Widen the historical 16:10 view, preserving its vertical field
                # of view when rendering the new 16:9 HD preview.
                camera.CreateHorizontalApertureAttr().Set(camera.GetVerticalApertureAttr().Get() * 16 / 9)
        metadata = dict(layer.customLayerData)
        metadata["background_texture_quality"] = "4K PBR diffuse, roughness and normal maps; 8K window image"
        layer.customLayerData = metadata
        layer.Save()
        path.write_text(path.read_text().rstrip() + "\n")
        records.append({"layer": str(path.relative_to(ROOT)), "previous_sha256": before,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "upgraded_materials": materials, "boxes_given_explicit_uvs": boxes})
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", help="Package folder names; defaults to every background layer")
    args = parser.parse_args()
    paths = sorted(HERE.glob("*_home*.usda"))
    if args.task:
        paths = [path for path in paths if any(path.name.startswith(folder + "_home") for folder in args.task)]
    result = upgrade(paths)
    report_path = ROOT / "validation/background_material_upgrade.json"
    report = json.loads(report_path.read_text()) if args.task and report_path.exists() else {}
    records = {record["layer"]: record for record in report.get("layers", [])}
    records.update({record["layer"]: record for record in result})
    report.update({"scope": "Optional background appearance only; original task USDs unchanged",
                   "layers": [records[path] for path in sorted(records)]})
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Upgraded", len(result), "background USD layers")
