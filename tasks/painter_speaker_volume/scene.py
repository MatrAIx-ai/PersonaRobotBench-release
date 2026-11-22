"""Construction-context scene; task dynamics are a free speaker and two passive buttons.

All geometry is authored locally from USD primitives. No scenery or goal-layer
authoring function is used to move task bodies during an executed episode.
"""
from pathlib import Path
import json

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from stamp_press_operation._support.scene_builder import ContributionBuilder
from stamp_press_operation._support.fixtures import SpringButtonSpec, build_spring_button

SPEAKER = "/World/Speaker/Body"
SEGMENTS = {0:"abcdef", 1:"bc", 2:"abdeg", 3:"abcdg", 4:"bcfg", 5:"acdfg",
            6:"acdefg", 7:"abc", 8:"abcdefg", 9:"abcdfg"}


def set_volume_display(stage, volume):
    """Update indicator visuals only; physical events determine the volume in runtime."""
    if not 0 <= int(volume) <= 100:
        raise ValueError("Display volume must be between 0 and 100")
    numbers = (1 if int(volume)==100 else None, (int(volume)//10)%10, int(volume)%10)
    for digit, number in enumerate(numbers):
        for segment in "abcdefg":
            prim = stage.GetPrimAtPath(f"{SPEAKER}/Display/Digit{digit}_{segment}")
            if prim:
                name = "DisplayLit" if segment in SEGMENTS.get(number, "") else "DisplayUnlit"
                UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material(stage.GetPrimAtPath("/World/Looks/"+name)))
    for index in range(10):
        prim = stage.GetPrimAtPath(f"{SPEAKER}/Display/Level{index}")
        if prim:
            name = "DisplayLit" if index < int(volume)//10 else "DisplayUnlit"
            UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material(stage.GetPrimAtPath("/World/Looks/"+name)))


class PainterScene(ContributionBuilder):
    def material(self, name, color, roughness=.8, metallic=0., emission=None):
        mat = UsdShade.Material.Define(self.stage, "/World/Looks/"+name)
        shader = UsdShade.Shader.Define(self.stage, str(mat.GetPath())+"/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if emission:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def bind(self, shape, material):
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
        return shape

    def segment(self, path, start, end, radius, color, collision=False):
        start, end = Gf.Vec3d(*start), Gf.Vec3d(*end)
        delta = end-start
        obj = UsdGeom.Capsule.Define(self.stage, path)
        obj.CreateRadiusAttr(radius)
        obj.CreateHeightAttr(max(0., delta.GetLength()-2*radius))
        obj.CreateAxisAttr("Z")
        obj.AddTranslateOp().Set((start+end)/2)
        q = Gf.Rotation(Gf.Vec3d(0,0,1), delta.GetNormalized()).GetQuat()
        obj.AddOrientOp().Set(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))
        return self.finish(obj, color, collision)

    def room(self):
        plaster = self.material("BarePlaster", (.67,.65,.59), .97)
        paint = self.material("FreshSagePaint", (.48,.60,.54), .86)
        primer = self.material("DrywallCompound", (.85,.83,.77), .99)
        floor = self.material("UnfinishedConcrete", (.42,.41,.38), .99)
        self.bind(UsdGeom.Cube(self.stage.GetPrimAtPath("/World/Floor")), floor)
        self.bind(self.cube("/World/Room/BackWall", (0,1.60,1.35), (4.0,.12,2.7), "cream",True),plaster)
        self.bind(self.cube("/World/Room/LeftReturn", (-2.,.74,1.35),(.12,1.84,2.7),"cream",True),plaster)
        # Primer seams remain exposed on the right of the partly painted wall.
        for index,x in enumerate((.55,1.45)):
            self.bind(self.cube(f"/World/Room/JointCompound{index}",(x,1.535,1.35),(.075,.009,2.63),"cream"),primer)
            for n in range(7):
                self.cylinder(f"/World/Room/Screw{index}_{n}",(x,1.528,.20+n*.38),.006,.003,"grey",axis="Y")
        self.bind(self.cube("/World/Room/PaintedArea",(-1.04,1.531,1.22),(1.80,.018,2.32),"green"),paint)
        # Discrete irregular roller edges make the incomplete work legible.
        for index,(z,width) in enumerate(((.35,.38),(.68,.30),(1.01,.42),(1.34,.28),(1.67,.37),(2.0,.23))):
            self.bind(self.cube(f"/World/Room/RollerEdge{index}",(-.14+width/2,1.529,z),(width,.022,.35),"green"),paint)
        self.cube("/World/Room/MaskingTape",(0,1.527,.045),(3.9,.014,.034),"blue")
        self.cube("/World/Room/DropCloth",(-.84,.95,.003),(1.65,1.06,.006),"cream")
        for i in range(6):
            self.cube(f"/World/Room/ClothCrease{i}",(-1.55+i*.28,.96,.008),(.012,.95,.004),"white")
        # Electrical outlet protected while the surrounding wall is painted.
        self.cube("/World/Room/OutletCover",(.90,1.517,.31),(.11,.025,.17),"blue")

    def painter(self):
        path="/World/Scenery/Painter"
        self.xform(path,(-.83,1.03,0))
        self.stage.GetPrimAtPath(path).SetCustomDataByKey("role","Static painter applying paint; not a simulated human policy")
        for side,x,y in (("Left",-.13,-.01),("Right",.13,-.12)):
            self.cube(path+"/"+side+"Boot",(x,y,.065),(.15,.26,.13),"brown")
            self.segment(path+"/"+side+"Shin",(x,y,.16),(x,y+.02,.53),.07,"cream")
            self.segment(path+"/"+side+"Thigh",(x,y+.02,.53),(x*.8,.02,.93),.09,"cream")
        self.sphere(path+"/Hips",(0,.02,.94),(.35,.23,.23),"cream")
        self.sphere(path+"/Shirt",(0,.04,1.22),(.43,.28,.49),"blue")
        self.cube(path+"/OverallBack",(0,-.104,1.23),(.31,.018,.37),"cream")
        for i,x in enumerate((-.12,.12)):
            self.cube(path+f"/OverallStrap{i}",(x,-.11,1.40),(.043,.02,.18),"cream")
        self.cylinder(path+"/Neck",(0,.05,1.49),.055,.08,"cream")
        self.sphere(path+"/Head",(0,.075,1.61),(.19,.21,.24),"cream")
        self.sphere(path+"/WhiteCap",(0,.075,1.70),(.21,.23,.10),"white")
        self.cube(path+"/CapBrim",(0,.18,1.68),(.19,.13,.012),"white")
        for side,shoulder,elbow,wrist in (
            ("Left",(-.22,.04,1.40),(-.28,.22,1.22),(-.08,.36,1.16)),
            ("Right",(.22,.04,1.40),(.27,.26,1.60),(.30,.42,1.83))):
            self.segment(path+"/"+side+"Sleeve",shoulder,elbow,.065,"blue")
            self.segment(path+"/"+side+"Forearm",elbow,wrist,.045,"cream")
            self.sphere(path+"/"+side+"Glove",wrist,(.09,.095,.11),"white")
        # Roller held against the partly painted wall, with its bent metal frame.
        self.segment(path+"/RollerGrip",(.30,.42,1.77),(.32,.445,1.98),.017,"orange")
        self.segment(path+"/RollerStem",(.32,.445,1.98),(.39,.45,2.06),.006,"silver")
        self.segment(path+"/RollerAxle",(.39,.45,2.06),(.20,.45,2.06),.006,"silver")
        self.cylinder(path+"/WetRoller",(.20,.454,2.06),.037,.23,"green",axis="X")
        supplies="/World/Scenery/PaintSupplies"
        self.cylinder(supplies+"/CanBottom",(-1.45,.60,.014),.14,.028,"white")
        self.ring(supplies+"/Can",(-1.45,.60,.16),.14,.28,"white",thickness=.012,collision=False)
        self.cylinder(supplies+"/Paint",(-1.45,.60,.22),.128,.006,"green")
        self.box_open_top(supplies+"/RollerTray",(-.82,.52,.02),(.43,.28,.055),.009,"black",False)
        self.cube(supplies+"/TrayPaint",(-.82,.56,.031),(.39,.15,.008),"green")

    def speaker(self):
        cfg=self.config
        position=cfg["speaker"]["position"]
        body=self.rigid(SPEAKER,position,cfg["speaker"]["mass"])
        body.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
        body.GetPrim().CreateAttribute("physxContactReport:threshold",Sdf.ValueTypeNames.Float).Set(0.)
        rubber=self.material("SpeakerRubber",(.045,.049,.047),.92)
        cabinet=self.material("SpeakerCabinet",(.12,.13,.115),.68)
        metal=self.material("GrilleMetal",(.20,.22,.21),.45,.7)
        self.material("DisplayLit",(.35,.95,.66),.4,emission=(.2,.75,.4))
        self.material("DisplayUnlit",(.015,.08,.045),.9)
        # Helpers author body-local coordinates from readable world coordinates.
        def cube(name,point,size,color="black",collision=True,material=None):
            local=tuple(point[i]-position[i] for i in range(3))
            obj=self.cube(SPEAKER+"/"+name,local,size,color,collision)
            return self.bind(obj,material) if material else obj
        def cylinder(name,point,radius,height,color="black",collision=False):
            local=tuple(point[i]-position[i] for i in range(3))
            return self.cylinder(SPEAKER+"/"+name,local,radius,height,color,collision,axis="Y")
        # Split collision shells leave empty stroke cavities behind the caps.
        cube("LowerCabinet",(.22,-.12,.42),(.62,.31,.78),material=cabinet)
        cube("ControlPanelBack",(.22,-.095,.95),(.62,.18,.28),material=cabinet)
        cube("TopBumper",(.22,-.12,1.10),(.66,.33,.045),material=rubber)
        cube("BottomBumper",(.22,-.12,.047),(.66,.33,.038),material=rubber)
        for i,x in enumerate((-.025,.465)):
            for j,y in enumerate((-.245,.005)):
                cube(f"Foot{i}_{j}",(x,y,.014),(.10,.10,.028),material=rubber)
        for i,z in enumerate((.30,.64)):
            cylinder(f"DriverRim{i}",(.22,-.281,z),.137,.012,"silver")
            cylinder(f"DriverCone{i}",(.22,-.291,z),.122,.016)
            cylinder(f"DriverDustcap{i}",(.22,-.302,z),.050,.012,"grey")
            for n in range(15):
                grille=cube(f"Grille{i}_{n}",(.22-.12+n*.017,-.312,z),(.004,.004,.245),"silver",False)
                self.bind(grille,metal)
        for i,x in enumerate((-.11,.55)):
            cube(f"EdgeGuard{i}",(x,-.245,.55),(.038,.054,.96),material=rubber)
        cube("HandleLeft",(.08,-.08,1.16),(.035,.045,.13),material=rubber)
        cube("HandleRight",(.36,-.08,1.16),(.035,.045,.13),material=rubber)
        cube("CarryHandle",(.22,-.08,1.218),(.30,.045,.035),material=rubber)
        cube("Display/Glass",(.22,-.293,1.055),(.27,.016,.10),collision=False)
        # Seven-segment numeric readout and a 10-step level bar.
        mapping={"a":(0,.031,True),"b":(.020,.016,False),"c":(.020,-.016,False),
                 "d":(0,-.031,True),"e":(-.020,-.016,False),"f":(-.020,.016,False),"g":(0,0,True)}
        for d,x in enumerate((.152,.216,.280)):
            for s,(dx,dz,horizontal) in mapping.items():
                cube(f"Display/Digit{d}_{s}",(x+dx,-.304,1.065+dz),(.034,.003,.006) if horizontal else (.006,.003,.024),"green",False)
        for i in range(10):
            cube(f"Display/Level{i}",(.106+i*.025,-.304,1.019),(.018,.003,.006),"green",False)
        metadata=[]
        for raw in cfg["controls"]:
            spec={k:v for k,v in raw.items() if k!="kind"}
            item=build_spring_button(self.stage,SpringButtonSpec(**spec))
            # Anchor the guide to the physical cabinet, not to the world.
            joint=UsdPhysics.PrismaticJoint(self.stage.GetPrimAtPath(item["joint_path"]))
            joint.CreateBody0Rel().SetTargets([SPEAKER])
            local=[spec["position"][i]-position[i] for i in range(3)]
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*local))
            # Sleeve geometry moves with the cabinet. Caps remain separate bodies.
            root=self.stage.GetPrimAtPath(item["root_path"])
            for child in list(root.GetChildren()):
                if child.GetName().startswith("Sleeve_") or child.GetName()=="BackGuard":
                    old=str(child.GetPath()); new=SPEAKER+"/"+raw["name"]+"_"+child.GetName()
                    Sdf.CopySpec(self.stage.GetRootLayer(),old,self.stage.GetRootLayer(),new)
                    prim=self.stage.GetPrimAtPath(new)
                    p=prim.GetAttribute("xformOp:translate").Get()
                    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(p[i]-position[i] for i in range(3))))
                    self.stage.RemovePrim(old)
            # +/- labels are attached to the actual dynamic cap (visual only).
            self.cube(item["body_path"]+"/Minus",(0,-.0105,0),(.055,.003,.009),"white")
            if raw["name"]=="volume_up":
                self.cube(item["body_path"]+"/Plus",(0,-.0105,0),(.009,.003,.055),"white")
            item.update(kind="spring",parent_body_path=SPEAKER,local_position=local)
            metadata.append(item)
        (self.root/"config/fixture_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
        set_volume_display(self.stage,cfg["initial_volume_percent"])

    def scene(self,unused):
        self.room()
        self.painter()
        self.speaker()
        self.camera("/World/Cameras/Detail",(1.18,-1.45,1.44),(.22,-.22,.98),focal=48)


def apply_reference(stage,persona):
    """Static volume-display preview; never establishes physical task completion."""
    personas=json.loads((Path(__file__).parent/"config/personas.json").read_text())
    set_volume_display(stage,personas[persona]["target_volume_percent"])


def build(root):
    root=Path(root).resolve()
    builder=PainterScene(root)
    builder.build_environment(builder.scene)
    builder.compose_robot()
    for persona in ("A","B"):
        stage=Usd.Stage.CreateNew(str(builder.out/f"goal_{persona}.usda"))
        stage.GetRootLayer().subLayerPaths=[builder.config["scene_name"]+"_g1.usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage,"Z")
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        stage.GetRootLayer().customLayerData={"preview_only":True,"persona":persona,"task_id":87,
            "note":"Directly authored display illustration; no physical press or robot execution is implied."}
        apply_reference(stage,persona)
        stage.GetRootLayer().Save()
    for path in builder.out.glob("*.usda"):
        stage=Usd.Stage.Open(str(path))
        errors=stage.GetCompositionErrors()
        if errors:
            raise RuntimeError(f"{path}: {errors}")
    print("Built Task 87 environment, G1 scene and preview-only goals")
