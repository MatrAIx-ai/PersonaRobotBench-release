"""High-resolution PBR materials for the optional environment layers."""
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

HERE = Path(__file__).resolve().parent
ASSETS = {"wood_floor.jpg": "wood_floor", "kitchen_wood.jpg": "kitchen_wood",
          "marble_01.jpg": "marble_01", "concrete_floor_painted.jpg": "concrete_floor_painted"}


def upgrade_material(stage, material_path, asset):
    """Bind 4K diffuse, roughness and OpenGL normal maps using existing UVs."""
    material = UsdShade.Material(stage.GetPrimAtPath(material_path))
    surface = UsdShade.Shader(stage.GetPrimAtPath(material_path + "/Surface"))
    diffuse = UsdShade.Shader(stage.GetPrimAtPath(material_path + "/Texture"))
    if not material or not surface or not diffuse:
        return False
    maps = {channel: HERE / "textures/hd" / f"{asset}_{channel}_4k.jpg"
            for channel in ("diff", "rough", "nor_gl")}
    if not all(path.is_file() for path in maps.values()):
        raise FileNotFoundError(f"Missing 4K material maps for {asset}")
    diffuse.GetInput("file").Set(Sdf.AssetPath(str(maps["diff"].relative_to(HERE))))
    reader = UsdShade.Shader(stage.GetPrimAtPath(material_path + "/UV"))
    for channel, name in (("rough", "Roughness"), ("nor_gl", "Normal")):
        texture = UsdShade.Shader.Define(stage, material_path + "/" + name)
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(maps[channel].relative_to(HERE))))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        if channel == "rough":
            texture.CreateOutput("r", Sdf.ValueTypeNames.Float)
            surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), "r")
        else:
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.GetPrim().SetCustomDataByKey("textureResolution", "4096x4096")
    material.GetPrim().SetCustomDataByKey("textureSource", "Poly Haven CC0")
    return True


def box_uv_mesh(stage, prim):
    """Give a visual box metre-scaled face UVs without changing its bounds.

    Previously converted cubes retain their authored ``size`` attribute.  It
    allows this upgrade to correct old face-stretched UVs as well as fresh
    cubes, while leaving the separately authored bevelled meshes untouched.
    """
    size = prim.GetAttribute("size")
    if not size or size.Get() is None:
        raise ValueError(f"Visual box has no authored size: {prim.GetPath()}")
    if not prim.IsA(UsdGeom.Cube):
        mesh = UsdGeom.Mesh(prim)
        if not mesh or list(mesh.GetFaceVertexCountsAttr().Get() or []) != [4] * 6:
            raise ValueError(f"Not a converted six-face box: {prim.GetPath()}")
    half = float(size.Get()) / 2
    transform = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    points = [Gf.Vec3f(x * half, y * half, z * half) for x, y, z in
              ((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
               (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))]
    indices = [0,3,2,1, 4,5,6,7, 0,1,5,4, 1,2,6,5, 2,3,7,6, 3,0,4,7]
    uv = []
    for offset in range(0, len(indices), 4):
        first, second, _, fourth = (Gf.Vec3d(points[index]) for index in indices[offset:offset+4])
        width = transform.TransformDir(second - first).GetLength()
        height = transform.TransformDir(fourth - first).GetLength()
        uv.extend(Gf.Vec2f(u, v) for u, v in ((0,0),(width,0),(width,height),(0,height)))
    mesh = UsdGeom.Mesh.Define(stage, prim.GetPath())
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                          UsdGeom.Tokens.faceVarying).Set(
        uv)
    mesh.GetPrim().SetCustomDataByKey("backgroundUvScale", "one UV repeat per metre")
    return mesh
