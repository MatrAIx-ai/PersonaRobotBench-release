"""Give displayColor-only geometry a bound material, so it renders as authored.

Some scenes author `primvars:displayColor` without a `material:binding`. USD viewers and
Isaac show the colour; renderers that read materials (Blender's importer, most path
tracers) show a default grey. This binds one `UsdPreviewSurface` per distinct display
colour and is idempotent: prims that already carry a binding are left alone.

  /home/robot/.venvs/amazon-litellm/bin/python scripts/bind_display_colors.py \
      tasks/whiteboard_reset/scenes/whiteboard_reset.usda [...]

Run it after a scene rebuild, like write_fixtures and export_bindings.
"""
import argparse
import sys

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

SKIP_PREFIXES = ("/World/Robot",)


def _bound(prim):
    return bool(prim.GetRelationship("material:binding").GetTargets())


def _display_color(prim):
    values = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if not values:
        return None
    return Gf.Vec3f(values[0])


def _material(stage, color, created):
    name = "displayColor_%03d_%03d_%03d" % tuple(max(0, min(255, round(c * 255))) for c in color)
    path = f"/World/Looks/{name}"
    if path in created:
        return UsdShade.Material(stage.GetPrimAtPath(path))
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    created.add(path)
    return material


def bind(stage):
    created, bound = set(), 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        if any(str(prim.GetPath()).startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        if _bound(prim):
            continue
        color = _display_color(prim)
        if color is None:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(stage, color, created))
        bound += 1
    return bound, len(created)


def bind_paths(paths):
    """Bind every scene in `paths`; returns (bound prims, materials) per file.

    Builders call this after writing their scenes, so a rebuild keeps the binding.
    """
    report = []
    for path in paths:
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise SystemExit(f"could not open {path}")
        bound, materials = bind(stage)
        stage.GetRootLayer().Save()
        report.append((str(path), bound, materials))
        print(f"{path}: bound {bound} prims to {materials} display-colour materials")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    code = 0
    for path in args.scenes:
        stage = Usd.Stage.Open(path)
        if stage is None:
            print(f"{path}: could not open", file=sys.stderr)
            code = 1
            continue
        if args.dry_run:
            count = sum(1 for prim in stage.Traverse() if prim.IsA(UsdGeom.Gprim)
                        and not any(str(prim.GetPath()).startswith(p) for p in SKIP_PREFIXES)
                        and not _bound(prim) and _display_color(prim) is not None)
            print(f"{path}: {count} prims would be bound")
            continue
        bound, materials = bind(stage)
        stage.GetRootLayer().Save()
        print(f"{path}: bound {bound} prims to {materials} display-colour materials")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
