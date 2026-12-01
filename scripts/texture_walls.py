"""Give flat-coloured walls a real plaster surface, in place.

Task scenes author room walls and partitions as one-colour boxes, and the derived context rooms
bind every wall to one flat ``Plaster`` look, so a wall renders as an untextured card. This binds
each wall to a tiled CC0 plaster set (Poly Haven ``beige_wall_001``, albedo made neutral) tinted to
the wall's authored colour, with world-scaled ``st`` (one tile per two metres). A wall is a box at least 1.8 m tall
and 1.2 m long and at most 0.2 m thick, measured along the world axes (a wall turned off them is
left alone), whose look is a plain colour (no texture, no opacity).
Geometry, transforms and physics are not touched. Idempotent.

  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.texture_walls            # every task
  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.texture_walls laptop_lid
"""
import argparse
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOT = Path(__file__).resolve().parents[1]
TEXTURE = "../../../home_backgrounds/textures/hd/wall_plaster_{}_2k.jpg"
TEXTURE_MEAN = 0.88  # mean albedo of the neutral diffuse map; the tint restores the wall's colour
TILE_M = 2.0
SKIP = ("door", "window", "glass", "mirror", "screen", "board", "curtain", "blind", "sign")


def _world_points(prim):
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    if prim.IsA(UsdGeom.Cube):
        half = (UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2
        local = [(x, y, z) for z in (-half, half) for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]
        counts, indices = [4] * 6, None
    else:
        mesh = UsdGeom.Mesh(prim)
        local, counts, indices = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
    return [matrix.Transform(Gf.Vec3d(*map(float, p))) for p in local], counts, indices


def _is_wall(points):
    size = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
    return size[2] >= 1.8 and min(size[:2]) <= 0.2 and max(size[:2]) >= 1.2


def _plain_colour(stage, prim):
    targets = prim.GetRelationship("material:binding").GetTargets()
    if not targets:
        return None
    source = targets[0]
    if source.name.endswith("_plaster"):  # already done: refresh from the look it was made from
        source = source.GetParentPath().AppendChild(source.name[:-len("_plaster")])
    surface = UsdShade.Shader(stage.GetPrimAtPath(source).GetChild("Surface")) if stage.GetPrimAtPath(source) else None
    if not surface:
        return None
    diffuse = surface.GetInput("diffuseColor")
    if not diffuse or diffuse.HasConnectedSource() or surface.GetInput("opacity") or diffuse.Get() is None:
        return None
    return source, tuple(diffuse.Get())


def _material(stage, source, colour):
    path = source.GetParentPath().AppendChild(source.name + "_plaster")
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path.AppendChild("Surface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, path.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def texture(name, suffix, space, output, kind):
        shader = UsdShade.Shader.Define(stage, path.AppendChild(name))
        shader.CreateIdAttr("UsdUVTexture")
        shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(TEXTURE.format(suffix))
        shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.CreateOutput(output, kind)
        return shader

    albedo = texture("Diffuse", "diff", "sRGB", "rgb", Sdf.ValueTypeNames.Float3)
    tint = [min(colour[i] / TEXTURE_MEAN, 1.0) for i in range(3)]
    albedo.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(albedo.ConnectableAPI(), "rgb")
    rough = texture("Roughness", "rough", "raw", "r", Sdf.ValueTypeNames.Float)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rough.ConnectableAPI(), "r")
    normal = texture("Normal", "nor_gl", "raw", "rgb", Sdf.ValueTypeNames.Float3)
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return material


def _uvs(points, counts, indices):
    """World-scaled st per face corner: the two axes a face spans most, in tiles."""
    uvs, cursor = [], 0
    for count in counts:
        face = [points[i] for i in indices[cursor:cursor + count]]
        cursor += count
        spans = sorted(range(3), key=lambda axis: max(p[axis] for p in face) - min(p[axis] for p in face))
        u, v = sorted(spans[1:])
        uvs.extend(Gf.Vec2f(p[u] / TILE_M, p[v] / TILE_M) for p in face)
    return uvs


def texture_walls(stage):
    changed = []
    for prim in stage.Traverse():
        # A context-room wall is a box mesh named *Wall; reading every mesh's points would crawl.
        if not (prim.IsA(UsdGeom.Cube) or (prim.IsA(UsdGeom.Mesh) and prim.GetName().endswith("Wall"))) or any(word in prim.GetName().lower() for word in SKIP):
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() != UsdGeom.Tokens.default_:
            continue
        if not stage.GetRootLayer().GetPrimAtPath(prim.GetPath()):  # authored in another layer: edit it there
            continue
        points, counts, indices = _world_points(prim)
        if not points or len(points) not in (8, 24) or not _is_wall(points):
            continue
        plain = _plain_colour(stage, prim)
        if not plain:
            continue
        source, colour = plain
        UsdShade.MaterialBindingAPI(prim).Bind(_material(stage, source, colour))
        if prim.IsA(UsdGeom.Mesh):
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(_uvs(points, counts, indices))
        else:
            from scripts.task_kit_scene import Builder
            size = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
            Builder.cube_uvs(None, prim, size, "wall", {"texel": 1.0 / TILE_M})
        changed.append(str(prim.GetPath()))
    return changed


def texture_task(name, dry_run=False):
    """Returns [(scene path, [wall prim paths])] for the task's base scene and its context room."""
    report = []
    scenes = ROOT / "tasks" / name / "scenes"
    for path in (scenes / (name + ".usda"), scenes / "context_room.usda"):
        if not path.exists():
            continue
        stage = Usd.Stage.Open(str(path))
        changed = texture_walls(stage)
        if changed and not dry_run:
            stage.GetRootLayer().Save()
        if changed:
            report.append((path, changed))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tasks", nargs="*", help="task package names; default: every package")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    names = args.tasks or sorted(p.name for p in (ROOT / "tasks").iterdir() if (p / "scenes").is_dir())
    total = 0
    for name in names:
        for path, changed in texture_task(name, args.dry_run):
            total += len(changed)
            print(f"{path.relative_to(ROOT)}: {len(changed)} walls: {', '.join(c.split('/')[-1] for c in changed)}")
    print(f"{total} walls")


if __name__ == "__main__":
    main()
