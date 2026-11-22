"""Characteristic procedural environments for temporal benchmark tasks."""
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scripts.task_kit_scene import Builder
from scripts.task_kit import rotation


class BehaviorBuilder(Builder):
    def scene(self, unused=None):
        b, cfg = self, self.config
        task = cfg["task_type"]
        if task in ("walking_companion", "vacuum_cleaning", "door_assistance", "greeting"):
            self.stage.GetPrimAtPath("/World/Floor").GetAttribute("xformOp:scale").Set(Gf.Vec3f(7, 10, .05))
        else:
            b.table("/World/Workbench", (0,.1,0), 1.8,1.05,.76)
        if task == "table_tennis":
            self.stage.RemovePrim("/World/Workbench")
            b.table("/World/TennisTable",(0,0,0),1.525,2.74,.76,"blue")
            b.cube("/World/TennisTable/CenterLine",(0,0,.7605),(.02,2.74,.001),"white")
            b.cube("/World/TennisTable/Net",(0,0,.836), (1.60,.006,.152),"white",True)
            for i,x in enumerate([-.32,.32]): b.cube(f"/World/ReturnTarget{i}",(x,.85,.761),(.45,.45,.001),"teal" if i else "orange")
        elif task == "walking_companion":
            for i,x in enumerate([-1.65,1.65]): b.cube(f"/World/CorridorWall{i}",(x,1.3,1.2),(.08,7,2.4),"cream",True)
            b.cube("/World/MeetingRoomThreshold",(0,3,.006),(3.2,.12,.012),"teal")
            b.cube("/World/MeetingRoomBack",(0,4.4,1.2),(3.3,.08,2.4),"cream",True)
            b.cube("/World/MeetingRoomSign",(1.5,3.0,1.5),(.02,.6,.25),"blue")
        elif task == "tree_drawing":
            b.cube("/World/Paper",(0,.08,.761),(.64,.70,.002),"white",True)
        elif task == "vacuum_cleaning":
            for i,(x,y) in enumerate(cfg["behavior"]["grid"]):
                b.cube(f"/World/DirtMarkers/Cell{i}",(x,y,.001),(.10,.10,.002),"brown")
            for i,x in enumerate([-1.15,1.15]): b.cube(f"/World/RoomWall{i}",(x,.1,.5),(.05,2.5,1),"cream",True)
            b.cube("/World/BackWall",(0,1.35,.5),(2.3,.05,1),"cream",True)
            b.cube("/World/Entrance",(0,-1.05,.003),(1,.12,.006),"teal")
        elif task == "part_retrieval":
            b.box_open_top("/World/ReceivingTray",(.48,.18,.78),(.4,.36,.07),.015,"wood")
        elif task == "modular_disassembly":
            # Slotted plinth: pegs fit into open channels rather than intersecting a solid cube.
            b.cube("/World/StandBase/Bottom",(0,.1,.765),(.66,.32,.01),"metal",True)
            for i,(x,w) in enumerate([(-.29,.08),(0,.32),(.29,.08)]):
                b.cube(f"/World/StandBase/Rail{i}",(x,.1,.785),(w,.30,.03),"metal",True)
        elif task == "object_search":
            b.table("/World/SearchShelf",(-.56,.2,0),.42,.34,.94,"wood")
            b.box_open_top("/World/SearchBox",(.55,.20,.79),(.36,.34,.11),.015,"wood")
            b.cube("/World/DrawerHousing/Back",(0,.44,.87),(.42,.025,.20),"wood",True)
            for i,x in enumerate([-.22,.22]): b.cube(f"/World/DrawerHousing/Side{i}",(x,.20,.87),(.02,.5,.20),"wood",True)
            b.cube("/World/DrawerHousing/Top",(0,.20,.985),(.46,.50,.03),"wood",True)
        elif task == "vegetable_cooking":
            b.cube("/World/Stove",(-.53,.25,.772),(.42,.40,.024),"black",True)
            b.cylinder("/World/Pan/Bottom",(-.53,.25,.782),.18,.016,"metal",True)
            b.ring("/World/Pan",(-.53,.25,.815),.18,.055,"metal")
            b.cube("/World/Pan/Handle",(-.80,.25,.81),(.22,.035,.03),"black",True)
            b.box_open_top("/World/Steamer",(0,.25,.80),(.38,.40,.16),.016,"silver")
            b.box_open_top("/World/Oven",(.57,.30,.78),(.44,.44,.38),.025,"metal")
            # Open front permits tray insertion; door provides the front collider.
            self.stage.RemovePrim("/World/Oven/Front")
            b.cube("/World/Oven/Top",(.57,.30,1.17),(.44,.44,.025),"metal",True)
        elif task == "door_assistance":
            for i,x in enumerate([-.65,.65]): b.cube(f"/World/DoorFrame/Post{i}",(x,0,1.05),(.12,.18,2.1),"wood",True)
            b.cube("/World/DoorFrame/Header",(0,0,2.08),(1.42,.18,.10),"wood",True)
            b.cube("/World/PassageMarker",(0,.65,.004),(1.1,.10,.008),"teal")
        elif task == "workstation_cleanup":
            for name,r in cfg["regions"].items():
                center=[(r["min_xy"][i]+r["max_xy"][i])/2 for i in (0,1)]
                size=[r["max_xy"][i]-r["min_xy"][i] for i in (0,1)]
                b.box_open_top("/World/Bins/"+name,(*center,r["surface_z"]),(*size,.08),.015,{"storage":"blue","trash":"grey","recycle":"green"}[name])
        elif task == "tool_handover":
            b.cube("/World/Receiver/Palm",(0,.65,1.0),(.09,.055,.05),"cream",True)
            b.cube("/World/Receiver/Forearm",(0,.84,1.0),(.075,.33,.075),"cream",True)
        for name,c in cfg["objects"].items(): self.make_object(name,c)
        for name,tool in cfg.get("sliding_tools",{}).items():
            base=cfg["objects"][name]["prim_path"]; jaw=cfg["objects"][tool["jaw"]]["prim_path"]
            UsdPhysics.ArticulationRootAPI.Apply(self.stage.GetPrimAtPath(base))
            joint=UsdPhysics.PrismaticJoint.Define(self.stage,base+"/JawSlide")
            joint.CreateBody0Rel().SetTargets([base]); joint.CreateBody1Rel().SetTargets([jaw])
            joint.CreateAxisAttr("X"); joint.CreateLocalPos0Attr(Gf.Vec3f(*tool["initial_offset"]))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0)); joint.CreateLocalRot0Attr(Gf.Quatf(1)); joint.CreateLocalRot1Attr(Gf.Quatf(1))
            joint.CreateLowerLimitAttr(tool["limits_m"][0]); joint.CreateUpperLimitAttr(tool["limits_m"][1])
            drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),"linear")
            drive.CreateStiffnessAttr(0); drive.CreateDampingAttr(.2)
            joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
            joint.GetPrim().CreateAttribute("physxJoint:jointFriction",Sdf.ValueTypeNames.Float).Set(.05)
            UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(jaw)).CreateFilteredPairsRel().AddTarget(base)
        if task=="table_tennis":
            mat=UsdShade.Material.Define(self.stage,"/World/Looks/BallRebound")
            physics=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            physics.CreateStaticFrictionAttr(.3); physics.CreateDynamicFrictionAttr(.2); physics.CreateRestitutionAttr(.85)
            mat.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
            mat.GetPrim().CreateAttribute("physxMaterial:restitutionCombineMode",Sdf.ValueTypeNames.Token).Set("max")
            for path in [cfg["objects"][n]["prim_path"] for n in ("ball","paddle","opponent_paddle")]+["/World/TennisTable/Top"]:
                for prim in Usd.PrimRange(self.stage.GetPrimAtPath(path)):
                    if prim.HasAPI(UsdPhysics.CollisionAPI): UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose="physics")
        for name,c in cfg.get("fixtures",{}).items():
            b.xform(c["prim_path"])
            b.fixture_link(name)
            path=c["link_path"]
            if c["kind"] == "door":
                # Hinged on its right edge (the link's origin) and reaching left, so that it swings open toward -y,
                # with a pull handle: a bar standing 7 cm off the panel's face toward the robot.
                b.cube(path+"/Panel",(-.55,0,1.0),(1.1,.05,2.0),"wood",True)
                b.cube(path+"/Handle",(-.96,-.06,1.0),(.03,.07,.15),"silver",True)
            elif c["kind"] == "drawer":
                b.box_open_top(path,(0,0,-.04),(.40,.42,.14),.014,"wood")
                b.cube(path+"/Handle",(0,-.25,.015),(.14,.055,.035),"silver",True)
            elif c["kind"] == "oven_door":
                b.cube(path+"/Panel",(0,0,.18),(.40,.025,.36),"black",True)
                b.cube(path+"/Window",(0,-.015,.18),(.30,.005,.23),"glass")
            else:
                depth=.40 if name=="steamer_lid" else .36
                b.cube(path+"/Panel",(0,-depth/2,.01),(.38,depth,.02),"silver" if name=="steamer_lid" else "wood",True)
                b.cube(path+"/Handle",(0,-depth/2,.03),(.12,.03,.025),"black",True)

    def make_object(self,name,c):
        b,path,size=self,c["prim_path"],c["size"]
        shape,col=c["shape"],c["color"]
        if c.get("fold_joints"):
            b.object_articulation(name)
        else:
            body=b.rigid(path,c["initial_position"],c["mass"],c.get("initial_orientation_wxyz",[1,0,0,0]))
            if c.get("kinematic"):
                UsdPhysics.RigidBodyAPI(body.GetPrim()).CreateKinematicEnabledAttr(True)
                # PhysX does not support CCD on these always-kinematic bodies.
                # Keep the Builder default for dynamic objects such as balls.
                body.GetPrim().CreateAttribute("physxRigidBody:enableCCD",Sdf.ValueTypeNames.Bool).Set(False)
        if shape == "case":
            # box_open_top's Z is the floor's top face. Keep the slab above
            # the supporting table, within the configured 0.10 m envelope.
            b.box_open_top(path,(0,0,-.038),(size[0],size[1],.088),.012,col)
            b.cube(path+"/Divider",(0,0,0),(.012,.25,.08),"grey",True)
            b.cube(path+"/UndersideLabel",(0,0,-.0507),(.18,.10,.001),"white")
            for i in range(7): b.cube(path+f"/Barcode{i}",(-.06+i*.02,0,-.0515),(.007,.065,.001),"black")
            lp=c["fold_joints"]["lid"]["link_path"]
            b.cube(lp+"/Panel",(0,-.14,.006),(.38,.28,.012),col,True)
        elif shape == "container": b.box_open_top(path,(0,0,-size[2]/2+.02),(size[0],size[1],size[2]-.02),.02,col)
        elif shape == "ball": b.sphere(path+"/Ball",(0,0,0),size,col,True)
        elif shape == "human":
            b.cube(path+"/Torso",(0,0,.10),(.30,.20,.65),col,True)
            b.cylinder(path+"/Neck",(0,0,.495),.055,.14,"cream",True)
            b.sphere(path+"/Head",(0,0,.69),(.25,.23,.25),"cream",True)
            for i,x in enumerate([-.1,.1]): b.cube(path+f"/Leg{i}",(x,0,-.5),(.11,.16,.7),"darkwood",True)
        elif shape == "paddle":
            b.cylinder(path+"/Face",(0,.04,0),.08,.018,col,True)
            b.cube(path+"/Handle",(0,-.09,0),(.025,.12,.022),"wood",True)
        elif shape == "opponent_paddle": b.cylinder(path+"/Face",(0,0,0),.11,.025,col,True,"Y")
        elif shape == "pen":
            b.cylinder(path+"/Barrel",(0,0,0),.007,.16,col,True,"Y")
            b.cone(path+"/Tip",(0,.09,0),.007,.02,"silver",True,"Y")
        elif shape == "vacuum":
            b.cube(path+"/Head",(0,0,0),size,col,True)
            b.cylinder(path+"/HoseSocket",(0,.04,.075),.025,.10,"black",True)
            for i,x in enumerate([-.10,.10]): b.cylinder(path+f"/Wheel{i}",(x,0,-.005),.025,.018,"black",True,"X")
        elif shape == "tongs":
            b.cube(path+"/FixedArm",(-.04,0,0),(.012,.25,.025),col,True)
            b.cube(path+"/SlideBridge",(0,-.115,0),(.092,.020,.025),col,True)
        elif shape == "tong_jaw": b.cube(path+"/MovingArm",(0,.005,0),size,col,True)
        elif shape == "scoop":
            b.box_open_top(path+"/Bowl",(0,.06,-.012),(.12,.14,.032),.008,col)
            b.cube(path+"/Handle",(0,-.075,0),(.025,.13,.02),col,True)
        elif shape == "peg":
            b.cylinder(path+"/Shaft",(0,0,0),.02,.4,col,True)
            b.cylinder(path+"/RingSupport",(0,0,-.08),.032,.015,"metal",True)
        elif shape == "ring": b.ring(path,(0,0,0),.037,.025,col,segments=24,thickness=.014)
        elif shape == "keys":
            b.ring(path+"/Keyring",(-.025,0,0),.023,.008,"silver",segments=16,thickness=.004)
            for i,y in enumerate([-.018,.018]): b.cube(path+f"/Key{i}",(.015,y,0),(.06,.012,.009),col,True)
        elif shape == "slotted_block":
            for i,x in enumerate([-.065,.065]): b.cube(path+f"/Side{i}",(x,0,0),(.09,.14,.06),col,True)
            b.cube(path+"/Bridge",(0,.06,0),(.04,.02,.06),col,True)
        elif shape == "ruler":
            b.cube(path+"/Body",(0,0,0),size,col,True)
            for i in range(31): b.cube(path+f"/Tick{i}",(-.145+i*.0096,.005,.0055),(.001,.016 if i%5==0 else .008,.001),"black")
        elif shape == "caliper":
            b.cube(path+"/Beam",(0,.025,0),(.25,.022,.015),col,True)
            b.cube(path+"/FixedJaw",(-.1,-.015,0),(.012,.08,.022),col,True)
        elif shape == "caliper_jaw":
            b.cube(path+"/MovingJaw",(0,-.015,0),size,col,True)
            b.cube(path+"/Readout",(0,.025,.012),(.035,.04,.015),"black",True)
        elif shape == "vegetable":
            if name=="broccoli":
                b.cylinder(path+"/Stalk",(0,0,-.01),.012,.03,"cream",True)
                b.sphere(path+"/Crown",(0,0,.006),size,col,True)
            else: b.cylinder(path+"/Slice",(0,0,0),.031,.05,col,True)
        elif shape in ("spatula","cutting_tool"):
            b.cube(path+"/Handle",(0,-size[1]*.27,0),(.025,size[1]*.45,size[2]),"black",True)
            b.cube(path+"/Blade",(0,size[1]*.20,0),(size[0],size[1]*.50,size[2]*.6),col,True)
            if shape=="cutting_tool": b.cube(path+"/SharpEdge",(0,size[1]*.45,0),(size[0],.008,.002),"red")
        elif shape == "tray": b.box_open_top(path,(0,0,-size[2]/2),tuple(size),.008,col)
        elif shape == "wedge":
            # Four small ascending slabs approximate a physical wedge.
            for i in range(4): b.cube(path+f"/Step{i}",(0,-.0525+i*.035,-.025+(.0125*(i+1))/2),(.10,.035,.0125*(i+1)),col,True)
        elif shape == "post_doorstop":
            # The wedge's four ascending slabs on the floor, a post rising from its tall end to hold it by, and before
            # its thin end, 0.30-0.40 m up, a pad standing 1 cm proud that the door rests against: against the thin end,
            # the door touched it at the floor, more than the package's 0.15 m from the doorstop's centre once it stands
            # 0.75 m tall (also with a board as tall as it, whose foot took the contact; a pad 0.25-0.35 m up was
            # touched at its lower edge, 0.17 m from the centre).
            bottom = -size[2]/2
            for i in range(4): b.cube(path+f"/Step{i}",(0,-.0525+i*.035,bottom+(.0125*(i+1))/2),(.10,.035,.0125*(i+1)),col,True)
            post = size[2]-.05
            b.cube(path+"/Post",(0,.05,bottom+.05+post/2),(.02,.02,post),col,True)
            b.cube(path+"/Pad",(0,-size[1]/2+.01,bottom+.35),(.10,.02,.10),col,True)
        elif shape == "screw":
            b.cylinder(path+"/Shaft",(0,0,0),.005,.045,col,True,"X")
            b.cylinder(path+"/Head",(-.025,0,0),.008,.008,col,True,"X")
        elif shape == "brush":
            b.cube(path+"/Head",(0,.04,0),(.16,.12,.04),col,True)
            b.cube(path+"/Handle",(0,-.095,.005),(.035,.14,.03),col,True)
            for i in range(8): b.cube(path+f"/Bristles{i}",(-.07+i*.02,.04,-.025),(.01,.10,.012),"black",True)
        else: b.cube(path+"/Body",(0,0,0),size,col,True)

    def apply_reference(self,stage,persona):
        super().apply_reference(stage,persona)
        reference=self.read_config("reference_goals.json")[persona]
        for name,tool in self.config.get("sliding_tools",{}).items():
            base=reference.get(name,{"position":self.config["objects"][name]["initial_position"],"orientation_wxyz":[1,0,0,0]})
            jaw=reference.get(tool["jaw"],{"position":self.config["objects"][tool["jaw"]]["initial_position"]})
            r=rotation(base["orientation_wxyz"])
            local_x=sum(r[i][0]*(jaw["position"][i]-base["position"][i]) for i in range(3))
            joint=stage.OverridePrim(self.config["objects"][name]["prim_path"]+"/JawSlide")
            joint.AddAppliedSchema("PhysicsJointStateAPI:linear")
            joint.CreateAttribute("state:linear:physics:position",Sdf.ValueTypeNames.Float,custom=False).Set(local_x-tool["initial_offset"][0])
            joint.CreateAttribute("state:linear:physics:velocity",Sdf.ValueTypeNames.Float,custom=False).Set(0)
        task=self.config["task_type"]
        traces=[]
        if task=="tree_drawing":
            traces=[[[x,y,.765] for x,y in line] for line in self.config["behavior"]["templates"][persona]]
        elif task=="walking_companion":
            x,y=self.config["behavior"]["offsets"][persona]
            traces=[[[x,y,.006],[x,y+3,.006]]]
        elif task=="table_tennis":
            x,y,z=self.config["return_zone"][persona]
            traces=[[[x*i/12,-.8+(y+.8)*i/12,.80+.45*math.sin(math.pi*i/12)] for i in range(13)]]
        elif task=="vacuum_cleaning":
            from scripts.behavior_task_logic import vacuum_path
            traces=[[[x,y,.006] for x,y in vacuum_path(self.config,persona)]]
        for i,points in enumerate(traces):
            # Thin primitive strokes render consistently in RTX and stay
            # visual-only. They illustrate an example, never contact evidence.
            for j,(a,b) in enumerate(zip(points,points[1:])):
                delta=Gf.Vec3d(*b)-Gf.Vec3d(*a)
                length=delta.GetLength()
                if length<1e-8: continue
                stroke=UsdGeom.Cylinder.Define(stage,f"/World/ReferenceVisualization/Trajectory{i}/Segment{j}")
                stroke.CreateAxisAttr("Z")
                stroke.CreateRadiusAttr(.0025)
                stroke.CreateHeightAttr(length)
                stroke.AddTranslateOp().Set((Gf.Vec3d(*a)+Gf.Vec3d(*b))/2)
                q=Gf.Rotation(Gf.Vec3d(0,0,1),delta/length).GetQuat()
                stroke.AddOrientOp().Set(Gf.Quatf(q.GetReal(),Gf.Vec3f(q.GetImaginary())))
                stroke.CreateDisplayColorAttr([Gf.Vec3f(.85,.15,.05)])
                UsdShade.MaterialBindingAPI.Apply(stroke.GetPrim()).Bind(UsdShade.Material.Get(stage,"/World/Looks/red"))
                stroke.GetPrim().CreateAttribute("referenceOnly",Sdf.ValueTypeNames.Bool).Set(True)
