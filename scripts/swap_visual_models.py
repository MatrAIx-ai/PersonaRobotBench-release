"""Show a real model where a task's furniture is a stack of boxes; keep the boxes as colliders.

``tasks/<task>/config/visual_models.json`` maps a prim group to a model in
``home_backgrounds/models`` (CC0 library models exported from Blender):

    {"/World/Sofa": {"model": "sofa_02", "source": "https://polyhaven.com/a/sofa_02", "ground": true}}

For each entry the group's existing gprims become invisible guides - their collision, mass and
transforms are untouched, so physics is exactly what it was - and a ``VisualModel`` child
references the model, scaled per axis onto the box the primitives occupied, so every surface
an object rests on stays where the collider is. ``"only": ["Top", "Leg"]`` limits the swap to
the children with those name prefixes and leaves the rest of the group as it is.
``"fit": "height"`` is for a person or anything else a per-axis stretch would deform: one scale
factor matches the model's height to the box, centred on it, standing on its base; ``"yaw"``
(degrees about z) turns the model, which faces -y at 0; ``"origin": true`` centres the
model's own origin on the box instead of its bounds (a figure with one arm out), and ``"height"`` (metres) replaces the
box height when the primitives hold something above the head. ``"model": null`` only hides the
primitives, for a stand-in that another entry's model already shows. ``"rotate": [x, y, z]``
(degrees) turns a model that lies along other axes before the box-to-box fit; with it,
``"fit": "uniform"`` keeps the model's proportions - one scale factor, the middle one of the three
per-axis factors, so the model matches the box on one axis, stays inside it on another and may pass
it on the third - for a thin or long object a per-axis stretch would deform. Idempotent.

  /home/robot/.venvs/amazon-litellm/bin/python -m scripts.swap_visual_models living_room [...]
"""
import argparse
import json
import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
MODELS = "../../../home_backgrounds/models/"
CHILD = "VisualModel"
HIDDEN = "visualSwap"  # customData on a hidden primitive: the purpose and visibility authored before the swap


def _authored(attribute):
    return str(attribute.Get()) if attribute and attribute.HasAuthoredValue() else ""


def _bounds(stage, prims):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    box = Gf.Range3d()
    for prim in prims:
        box.UnionWith(cache.ComputeWorldBound(prim).ComputeAlignedRange())
    return box


def swap(stage, group_path, model, ground=False, quarter_turn=False, only=None, fit=None, yaw=0.0, origin=False, height=None, rotate=None):
    group = stage.GetPrimAtPath(group_path)
    if not group:
        raise SystemExit(f"{group_path}: no such prim")
    child_path = group.GetPath().AppendChild(CHILD)
    solids = [prim for prim in Usd.PrimRange(group)
              if prim.IsA(UsdGeom.Gprim) and not prim.GetPath().HasPrefix(child_path)]
    if only:  # e.g. the top and legs of a table that also carries an appliance or a backsplash
        solids = [prim for prim in solids
                  if prim.GetPath().GetParentPath() == group.GetPath() and prim.GetName().startswith(tuple(only))]
    # Bounds in the group's own frame: the group may be moved or turned, the model must follow it.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    to_local = UsdGeom.Xformable(group).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    target = Gf.Range3d()
    for prim in solids:
        target.UnionWith(cache.ComputeRelativeBound(prim, group).ComputeAlignedRange())
    if ground:  # the primitives float above the floor (a sofa without legs): the model stands on it
        floor = to_local.Transform(Gf.Vec3d(0, 0, 0))[2]
        target = Gf.Range3d(Gf.Vec3d(target.GetMin()[0], target.GetMin()[1], floor), target.GetMax())
    for prim in solids:
        imageable = UsdGeom.Imageable(prim)
        if prim.GetCustomDataByKey(HIDDEN) is None:  # first swap: remember what was authored before it
            prim.SetCustomDataByKey(HIDDEN, {"purpose": _authored(imageable.GetPurposeAttr()),
                                             "visibility": _authored(imageable.GetVisibilityAttr())})
        imageable.CreatePurposeAttr("guide")
        imageable.CreateVisibilityAttr("invisible")
    if model is None:  # a stand-in another entry's model already shows (a hand bracket): hide only
        return len(solids), None

    asset = ROOT / "home_backgrounds" / "models" / model / (model + ".usdc")
    source_stage = Usd.Stage.Open(str(asset))
    source = _bounds(source_stage, [p for p in source_stage.Traverse() if p.IsA(UsdGeom.Gprim)])
    corner = target.GetMin()
    size, low, high = target.GetSize(), source.GetMin(), source.GetMax()
    turn = 90.0 if quarter_turn else 0.0
    if fit == "height":
        scale = [(height or size[2]) / source.GetSize()[2]] * 3
        turn, mid, base = yaw, target.GetMidpoint(), (0.0, 0.0) if origin else source.GetMidpoint()
        anchor = Gf.Vec3d(mid[0], mid[1], target.GetMin()[2])
        cos, sin = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        offset = [anchor[0] - scale[0] * (cos * base[0] - sin * base[1]),
                  anchor[1] - scale[0] * (sin * base[0] + cos * base[1]),
                  anchor[2] - scale[0] * low[2]]
    elif quarter_turn:  # the model's width runs along the group's depth: (x, y) -> (-y, x)
        scale = [size[1] / source.GetSize()[0], size[0] / source.GetSize()[1], size[2] / source.GetSize()[2]]
        offset = [corner[0] + scale[1] * high[1], corner[1] - scale[0] * low[0], corner[2] - scale[2] * low[2]]
    else:
        scale = [size[i] / source.GetSize()[i] for i in range(3)]
        offset = [corner[i] - low[i] * scale[i] for i in range(3)]

    stage.RemovePrim(child_path)
    visual = UsdGeom.Xform.Define(stage, child_path)
    visual.GetPrim().GetReferences().AddReference(MODELS + f"{model}/{model}.usdc")
    if rotate:  # the model lies along other axes than the primitives: turn it, then fit box to box
        move, stretch, spin = visual.AddTranslateOp(), visual.AddScaleOp(), visual.AddRotateXYZOp()
        spin.Set(Gf.Vec3f(*rotate))
        turned = Gf.BBox3d(source, spin.GetOpTransform(Usd.TimeCode.Default())).ComputeAlignedRange()
        scale = [size[i] / turned.GetSize()[i] for i in range(3)]
        if fit == "uniform":  # one factor, centred on the box and resting on its base
            scale = [sorted(scale)[1]] * 3
            centre, middle = target.GetMidpoint(), turned.GetMidpoint()
            move.Set(Gf.Vec3d(centre[0] - middle[0] * scale[0], centre[1] - middle[1] * scale[0],
                              corner[2] - turned.GetMin()[2] * scale[0]))
            stretch.Set(Gf.Vec3f(*scale))
            return len(solids), [round(v, 3) for v in scale]
        move.Set(Gf.Vec3d(*[corner[i] - turned.GetMin()[i] * scale[i] for i in range(3)]))
        stretch.Set(Gf.Vec3f(*scale))
        return len(solids), [round(v, 3) for v in scale]
    visual.AddTranslateOp().Set(Gf.Vec3d(*offset))
    if turn:
        visual.AddRotateZOp().Set(turn)
    visual.AddScaleOp().Set(Gf.Vec3f(*scale))
    return len(solids), [round(v, 3) for v in scale]


def restore(stage, group_path):
    """Undo a swap: drop the model and give the primitives the purpose and visibility they had."""
    group = stage.GetPrimAtPath(group_path)
    child_path = group.GetPath().AppendChild(CHILD)
    if not any(prim.GetCustomDataByKey(HIDDEN) is not None for prim in Usd.PrimRange(group)):
        raise SystemExit(f"{group_path}: no pre-swap record on its primitives, nothing to restore from")
    stage.RemovePrim(child_path)
    for prim in Usd.PrimRange(group):
        before = prim.GetCustomDataByKey(HIDDEN)
        if before is None:  # not hidden by a swap that recorded it: leave its opinions alone
            continue
        for name in ("purpose", "visibility"):
            if before.get(name):
                prim.GetAttribute(name).Set(before[name])
            else:
                prim.RemoveProperty(name)
        prim.ClearCustomDataByKey(HIDDEN)


def swap_task(name):
    package = ROOT / "tasks" / name
    plan_path = package / "config" / "visual_models.json"
    if not plan_path.exists():
        return []
    stage = Usd.Stage.Open(str(package / "scenes" / (name + ".usda")))
    report = [(group, entry["model"], *swap(stage, group, entry["model"], entry.get("ground", False),
                                               entry.get("quarter_turn", False), entry.get("only"),
                                               entry.get("fit"), entry.get("yaw", 0.0), entry.get("origin", False), entry.get("height"), entry.get("rotate")))
              for group, entry in json.loads(plan_path.read_text()).items()]
    stage.GetRootLayer().Save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tasks", nargs="+")
    for name in parser.parse_args().tasks:
        for group, model, solids, scale in swap_task(name):
            print(f"{name}: {group} -> {model} ({solids} primitives kept as colliders, scale {scale})")


if __name__ == "__main__":
    main()
