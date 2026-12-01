"""Give a scene's legacy flat Looks real surface parameters, in place.

Older builders wrote every look as one diffuse colour at roughness 0.4 with no metallic,
opacity or texture, so metal, glass, wood and plastic all render as the same matte
plastic. This rewrites those looks from the material table in ``scripts/task_kit_scene.py``
(the one Task 100 uses): per-name metallic and roughness, glass opacity and IOR, and the
CC0 wood/floor texture sets on box geometry, which gets world-scaled ``st``. Geometry,
transforms and physics are not touched. It is idempotent: a look that already carries
``metallic`` is left alone.

  /home/robot/.venvs/amazon-litellm/bin/python scripts/upgrade_legacy_looks.py \\
      tasks/wine_bottle/scenes/wine_bottle.usda [...]

Run it on the base scene (the goal and robot layers sublayer it) after a rebuild by a
builder that still writes the flat block.
"""
import argparse
import sys

from pxr import Usd, UsdGeom, UsdShade

from scripts.task_kit_scene import Builder, _material_params

# Look names other builders use for the same surfaces.
ALIASES = {"gray": "grey", "oak": "wood", "steel": "metal", "trim": "white",
           "plaster": "cream", "paper": "white", "ivory": "cream", "dark": "bezel"}
FROSTED = {"metallic": 0.0, "roughness": 0.35, "opacity": 0.55, "ior": 1.5}
# Stone is right for a floor, wrong for every grey appliance: grey keeps its colour.
TEXTURED = {"wood", "darkwood", "floor"}


def _params(name):
    key = name.lower()
    if key == "frostedglass":
        return key, FROSTED
    key = ALIASES.get(key, key)
    params = dict(_material_params(key))
    if key not in TEXTURED:
        params.pop("tex", None)
    params.pop("emissive", None)
    params.pop("emissive_tex", None)
    return key, params


def _legacy(surface):
    if surface.GetIdAttr().Get() != "UsdPreviewSurface":
        return False
    if surface.GetInput("metallic") or surface.GetInput("diffuseColor").HasConnectedSource():
        return False
    return True


def _world_size(prim):
    size = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return tuple(size * matrix.GetRow3(axis).GetLength() for axis in range(3))


def upgrade(stage):
    """Returns (looks upgraded, cubes given st, prims moved to an untextured twin)."""
    looks = stage.GetPrimAtPath("/World/Looks")
    if not looks:
        return 0, 0, 0
    textured, upgraded = {}, 0
    for prim in list(looks.GetChildren()):
        surface = UsdShade.Shader(prim.GetChild("Surface"))
        if not prim.IsA(UsdShade.Material) or not surface or not _legacy(surface):
            continue
        color = surface.GetInput("diffuseColor").Get()
        if color is None:
            continue
        name = prim.GetName()
        key, params = _params(name)
        Builder.surface_material(None, stage, name, color, params)
        upgraded += 1
        if params.get("tex"):
            textured[prim.GetPath()] = (name, color, params)
    cubes = moved = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        targets = prim.GetRelationship("material:binding").GetTargets()
        if not targets or targets[0] not in textured:
            continue
        name, color, params = textured[targets[0]]
        if prim.IsA(UsdGeom.Cube):
            Builder.cube_uvs(None, prim, _world_size(prim), name, params)
            cubes += 1
        elif not prim.GetAttribute("primvars:st").HasAuthoredValue():
            # No st to sample: a textured look would render one texel. Same surface, no maps.
            flat = dict(params)
            flat.pop("tex")
            twin = Builder.surface_material(None, stage, name + "_solid", color, flat)
            UsdShade.MaterialBindingAPI(prim).Bind(twin)
            moved += 1
    return upgraded, cubes, moved


def upgrade_paths(paths):
    report = []
    for path in paths:
        stage = Usd.Stage.Open(str(path))
        result = upgrade(stage)
        if result[0]:
            stage.GetRootLayer().Save()
        report.append((str(path), *result))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="+")
    args = parser.parse_args()
    for path, looks, cubes, moved in upgrade_paths(args.scenes):
        print(f"{path}: {looks} looks, {cubes} cubes with st, {moved} moved to solid twins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
