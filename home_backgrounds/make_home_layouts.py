"""Create initial/A/B home-view stages without changing the published task USDs."""
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom
from home_cameras import CAMERA_POSES, DEFAULT_POSE

HERE=Path(__file__).resolve().parent
TASKS=("shared_desk","glass_organization","lift_table","travel_packing",
       "coffee_station","kitchen_organization","shoe_storage","laundry_organization",
       "dining_table","bedside_table","mug_handover","living_room")
for task in TASKS:
    template=HERE/("kitchen_organization_home.usda" if task=="kitchen_organization" else task+"_home.usda")
    layer=Sdf.Layer.FindOrOpen(str(template))
    if not layer:raise RuntimeError("Cannot open "+str(template))
    for layout in ("initial","A","B"):
        target=HERE/f"{task}_home_{layout}.usda"
        if not layer.Export(str(target)):raise RuntimeError("Cannot export "+str(target))
        out=Sdf.Layer.FindOrOpen(str(target))
        scene_name=f"{task}_g1.usda" if layout=="initial" else f"goal_{layout}.usda"
        out.subLayerPaths=[f"../tasks/{task}/scenes/{scene_name}"]
        out.Save()
        stage=Usd.Stage.Open(str(target))
        if not stage or stage.GetCompositionErrors():
            raise RuntimeError((str(target),stage.GetCompositionErrors() if stage else "failed to open"))
        stage.SetEditTarget(stage.GetRootLayer())
        camera=UsdGeom.Camera(stage.GetPrimAtPath("/World/Cameras/Overview"))
        if not camera:
            raise RuntimeError((str(target),"missing overview camera"))
        camera.CreateFocalLengthAttr().Set(22.0)
        camera.CreateHorizontalApertureAttr().Set(15.0 * 16 / 9)
        camera.CreateVerticalApertureAttr().Set(15.0)
        position,look_at=CAMERA_POSES.get(task,DEFAULT_POSE)
        transform=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*position),Gf.Vec3d(*look_at),
                                          Gf.Vec3d(0,0,1)).GetInverse()
        camera.GetPrim().GetAttribute("xformOp:transform").Set(transform)
        stage.GetRootLayer().Save()
        target.write_text(target.read_text().rstrip() + "\n")
        print("READY",task,layout,flush=True)
