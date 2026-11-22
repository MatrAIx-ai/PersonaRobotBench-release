"""Task-specific rigid geometry, furniture and articulated setup fixtures."""
import math
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdLux

from scripts.task_kit import AXES, quat_axis_angle, quat_multiply, rotation
from scripts.task_kit_scene import Builder


# Small physical labels avoid a font or texture dependency. Glyphs face the user
# at negative Y. Text is also retained as USD metadata and object semantics.
GLYPHS = {
    "A": ["010", "101", "111", "101", "101"], "B": ["110", "101", "110", "101", "110"],
    "C": ["011", "100", "100", "100", "011"], "D": ["110", "101", "101", "101", "110"],
    "E": ["111", "100", "110", "100", "111"], "F": ["111", "100", "110", "100", "100"],
    "G": ["011", "100", "101", "101", "011"], "H": ["101", "101", "111", "101", "101"],
    "I": ["111", "010", "010", "010", "111"], "J": ["001", "001", "001", "101", "010"],
    "K": ["101", "101", "110", "101", "101"], "L": ["100", "100", "100", "100", "111"],
    "M": ["101", "111", "111", "101", "101"], "N": ["101", "111", "111", "111", "101"],
    "O": ["010", "101", "101", "101", "010"], "P": ["110", "101", "110", "100", "100"],
    "Q": ["010", "101", "101", "111", "011"], "R": ["110", "101", "110", "101", "101"],
    "S": ["011", "100", "010", "001", "110"], "T": ["111", "010", "010", "010", "010"],
    "U": ["101", "101", "101", "101", "111"], "V": ["101", "101", "101", "101", "010"],
    "W": ["101", "101", "111", "111", "101"], "X": ["101", "101", "010", "101", "101"],
    "Y": ["101", "101", "010", "010", "010"], "Z": ["111", "001", "010", "100", "111"],
    "1": ["010", "110", "010", "010", "111"], "2": ["110", "001", "010", "100", "111"],
    "3": ["110", "001", "010", "001", "110"], "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "110", "001", "110"], "6": ["011", "100", "110", "101", "010"],
}


class SetupBuilder(Builder):
    def label(self, path, text, size, color="cream"):
        self.stage.GetPrimAtPath(path).CreateAttribute("persona:label", Sdf.ValueTypeNames.String).Set(text)
        lines = text.upper().split(" ")
        w, d, h = size
        pitch = min(w/max(4*max(map(len, lines)), 1)*.85, h/(6*len(lines)+2))
        for line, word in enumerate(lines):
            for c, char in enumerate(word):
                for row, pixels in enumerate(GLYPHS.get(char, ["000"]*5)):
                    for col, pixel in enumerate(pixels):
                        if pixel == "1":
                            self.cube(path+f"/Label{line}_{c}_{row}_{col}",
                                      ((4*c+col-(4*len(word)-2)/2)*pitch, -d/2-.001,
                                       ((len(lines)-1)*3-line*6+2-row)*pitch),
                                      (pitch*.8, .001, pitch*.8), color)

    def primitive(self, path, spec):
        kind = spec.get("kind", "cube")
        pos, color = spec.get("position", [0, 0, 0]), spec.get("color", "metal")
        collision = spec.get("collision", True)
        if kind == "cube":
            shape = self.cube(path, pos, spec["size"], color, collision, spec.get("yaw", 0), spec.get("pitch", 0))
            if spec.get("rotate_y_deg"):
                operations = shape.GetOrderedXformOps()
                rotation_op = shape.AddRotateYOp()
                rotation_op.Set(float(spec["rotate_y_deg"]))
                # Apply rotation before the nonuniform size scale: fan blades
                # rotate around their Y shaft, not around their long X axis.
                index = next(i for i, op in enumerate(operations) if op.GetOpType() == UsdGeom.XformOp.TypeScale)
                operations.insert(index, rotation_op)
                shape.SetXformOpOrder(operations)
        elif kind == "cylinder":
            self.cylinder(path, pos, spec["radius"], spec["height"], color, collision, spec.get("axis", "Z"))
        elif kind == "sphere":
            self.sphere(path, pos, spec["size"], color, collision)
        else:
            raise ValueError("Unknown fixture primitive: " + kind)

    def object_shape(self, path, obj):
        w, d, h = obj["size"]
        color, shape = obj.get("color", "blue"), obj.get("shape", "box")
        if shape == "book":
            self.cube(path+"/Pages", [0, 0, 0], [w*.84, d*.96, h*.94], "cream", True)
            for i, x in enumerate((-w*.46, w*.46)):
                self.cube(path+f"/Cover{i}", [x, 0, 0], [w*.08, d, h], color, True)
            self.cube(path+"/Spine", [0, -d*.48, 0], [w, d*.04, h], color, True)
        elif shape == "bottle":
            self.cylinder(path+"/Body", [0, 0, -h*.08], min(w, d)/2, h*.84, color, True)
            self.cylinder(path+"/Neck", [0, 0, h*.39], min(w, d)*.21, h*.22, color, True)
            self.cylinder(path+"/Cap", [0, 0, h*.48], min(w, d)*.23, h*.04, "white", True)
        elif shape == "fruit":
            self.sphere(path+"/Fruit", [0, 0, .004], [w, d, h-.008], color, True)
            self.cylinder(path+"/FlatSupport", [0, 0, -h/2+.003], min(w, d)*.22, .006, color, True)
        elif shape == "keys":
            self.ring(path+"/Ring", [-w*.3, 0, 0], d*.32, h, "silver", segments=12, thickness=.007)
            for i, y in enumerate((-d*.20, d*.20)):
                self.cube(path+f"/Key{i}", [w*.12, y, 0], [w*.72, d*.16, h], "silver", True)
                self.cube(path+f"/Tooth{i}", [w*.37, y+d*.1, 0], [w*.13, d*.16, h], "silver", True)
        elif shape == "dumbbell":
            self.cylinder(path+"/Handle", [0, 0, 0], h*.16, w*.75, "silver", True, "X")
            for i, x in enumerate((-w*.38, w*.38)):
                self.cube(path+f"/Weight{i}", [x, 0, 0], [w*.24, d, h], "metal", True)
        elif shape == "wrench":
            # Local +X is the pickup handle; open working end is at -X.
            self.cube(path+"/Handle", [w*.12, 0, 0], [w*.76, d*.32, h], "silver", True)
            self.cube(path+"/HeadBack", [-w*.3, 0, 0], [w*.12, d, h], "silver", True)
            for i, y in enumerate((-d*.36, d*.36)):
                self.cube(path+f"/Jaw{i}", [-w*.42, y, 0], [w*.16, d*.28, h], "silver", True)
            self.cube(path+"/HandleGrip", [w*.30, 0, h*.505], [w*.24, d*.30, .001], "blue")
        elif shape == "trowel":
            self.cube(path+"/Blade", [-w*.14, 0, -h*.2], [w*.7, d, h*.16], "silver", True)
            self.cube(path+"/Grip", [w*.31, 0, h*.08], [w*.38, d*.3, h*.75], "wood", True)
        elif shape in ("pencil", "marker", "ruler"):
            self.cube(path+"/Tool", [0, 0, 0], [w, d, h], color, True)
            if shape == "ruler":
                for i in range(12):
                    self.cube(path+f"/Graduation{i}", [-w*.45+i*w*.08, 0, h/2+.0005], [.001, d*.6, .001], "black")
        elif shape == "square":
            self.cube(path+"/LongArm", [0, -d/2+h/2, 0], [w, h, h], color, True)
            self.cube(path+"/ShortArm", [-w/2+h/2, 0, 0], [h, d, h], color, True)
        elif shape == "hardhat":
            # Convex dome above a flat brim: a stable pickup object, no fabric liner.
            points = []
            rings, segments = 7, 24
            for i in range(rings+1):
                angle = (math.pi/2)*i/rings
                for j in range(segments):
                    az = 2*math.pi*j/segments
                    points.append((w*.44*math.cos(angle)*math.cos(az), d*.44*math.cos(angle)*math.sin(az),
                                   -h*.35+h*.85*math.sin(angle)))
            faces = []
            for i in range(rings):
                for j in range(segments):
                    faces.extend((i*segments+j, i*segments+(j+1)%segments,
                                  (i+1)*segments+(j+1)%segments, (i+1)*segments+j))
            mesh = UsdGeom.Mesh.Define(self.stage, path+"/Dome")
            mesh.CreatePointsAttr(points)
            mesh.CreateFaceVertexCountsAttr([4]*(rings*segments))
            mesh.CreateFaceVertexIndicesAttr(faces)
            self.finish(mesh, color, True)
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            self.cube(path+"/Brim", [0, 0, -h*.425], [w, d, h*.15], color, True)
        elif shape == "pillow":
            self.cube(path+"/Cushion", [0, 0, 0], [w, d, h], color, True)
            self.cube(path+"/Seam", [0, -d/2-.001, 0], [w*.90, .002, .005], "white")
        elif shape == "mat":
            self.cube(path+"/Foam", [0, 0, 0], [w, d, h], color, True)
            for i in range(9):
                self.cube(path+f"/GripLine{i}", [0, -d*.4+i*d*.1, h/2+.0005], [w*.9, .006, .001], "darkgreen")
        else:
            self.cube(path+"/Body", [0, 0, 0], [w, d, h], color, True)
        if obj.get("label"):
            if shape == "hardhat":
                # A physical nameplate gives the lettering a flat support on
                # the curved helmet; its bottom meets the brim.
                plate = path+"/SizePlate"
                self.xform(plate, [0, 0, -h*.10])
                self.cube(plate+"/Backing", [0, -d/2+.002, 0], [w*.28, .006, h*.50], "black")
                self.label(plate, obj["label"], [w*.26, d+.002, h*.46], "white")
            else:
                self.label(path, obj["label"], obj["size"])

    def fixture_pose(self, name, values):
        f = self.config["fixtures"][name]
        value = values[name]
        if f["type"] == "revolute":
            q = quat_axis_angle(f["axis"], value)
            p = f["link_initial_position"]
        else:
            q = [1, 0, 0, 0]
            p = [f["link_initial_position"][i]+AXES[f["axis"]][i]*value for i in range(3)]
        if f.get("parent_fixture"):
            pp, pq = self.fixture_pose(f["parent_fixture"], values)
            offset = f.get("parent_offset", [0, 0, 0])
            matrix = rotation(pq)
            p = [pp[i]+sum(matrix[i][j]*offset[j] for j in range(3)) for i in range(3)]
            q = quat_multiply(pq, q)
        return p, q

    def apply_reference(self, stage, persona):
        super().apply_reference(stage, persona)
        values = {n: math.radians(f["initial"]) if f["type"] == "revolute" else f["initial"]
                  for n, f in self.config.get("fixtures", {}).items()}
        values.update({n: target["joint_position"] for n, target in self.read_config("reference_goals.json")[persona].items()
                       if n in values})
        for name, f in self.config.get("fixtures", {}).items():
            if f.get("parent_fixture"):
                p, q = self.fixture_pose(name, values)
                link = stage.OverridePrim(f["link_path"])
                link.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p))
                link.GetAttribute("xformOp:orient").Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
            if f.get("coupled_to_fixture"):
                drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(f["joint_path"]), "angular")
                drive.GetTargetPositionAttr().Set(math.degrees(values[name]))

    def scene(self, _):
        self.cube("/World/Background/RearWall", [0, 1.6, 1.35], [3.8, .08, 2.7], "cream", True)
        if self.config.get("inspection_light"):
            light = UsdLux.RectLight.Define(self.stage, "/World/Lights/Inspection")
            light.CreateIntensityAttr(1200)
            light.CreateWidthAttr(.5)
            light.CreateHeightAttr(.4)
            light.AddTranslateOp().Set(Gf.Vec3d(.46, -.23, 1.8))
        for i, f in enumerate(self.config.get("furniture", [])):
            path = "/World/Furniture/"+f.get("name", "Item"+str(i))
            if f["kind"] == "table":
                self.table(path, f.get("position", [0, 0, 0]), f["width"], f["depth"], f["surface"], f.get("color", "wood"))
            elif f["kind"] == "tray":
                self.xform(path)
                self.box_open_top(path, f["position"], f["size"], f.get("wall", .012), f.get("color", "teal"))
            else:
                self.primitive(path, f)
        for name, region in self.config.get("regions", {}).items():
            if region.get("marker"):
                lo, hi = region["min_xy"], region["max_xy"]
                self.cube("/World/Markers/"+name, [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, region["surface_z"]+.0005],
                          [hi[0]-lo[0], hi[1]-lo[1], .001], region.get("color", "teal"))
        for name, obj in self.config["objects"].items():
            self.rigid(obj["prim_path"], obj["initial_position"], obj["mass"], obj.get("initial_orientation_wxyz", [1, 0, 0, 0]))
            self.object_shape(obj["prim_path"], obj)
        values = {n: math.radians(f["initial"]) if f["type"] == "revolute" else f["initial"]
                  for n, f in self.config.get("fixtures", {}).items()}
        for name, f in self.config.get("fixtures", {}).items():
            if not self.stage.GetPrimAtPath(f["prim_path"]):
                self.xform(f["prim_path"])
            link = self.fixture_link(name)
            if f.get("counterbalanced"):
                link.GetPrim().CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
            if f.get("parent_fixture"):
                parent = self.config["fixtures"][f["parent_fixture"]]
                joint = UsdPhysics.Joint(self.stage.GetPrimAtPath(f["joint_path"]))
                joint.CreateBody0Rel().SetTargets([parent["link_path"]])
                joint.CreateLocalPos0Attr(Gf.Vec3f(*f.get("parent_offset", [0, 0, 0])))
                p, q = self.fixture_pose(name, values)
                link.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p))
                link.GetPrim().GetAttribute("xformOp:orient").Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
            for i, shape in enumerate(f["geometry"]):
                self.primitive(f["link_path"]+"/Part"+str(i), shape)
            if f.get("hold_drive"):
                joint = self.stage.GetPrimAtPath(f["joint_path"])
                kind = "angular" if f["type"] == "revolute" else "linear"
                drive = UsdPhysics.DriveAPI(joint, kind)
                drive.CreateStiffnessAttr(f.get("hold_stiffness", 20000.0))
                drive.CreateTargetPositionAttr(float(f["initial"]))
            if f.get("coupled_to_fixture"):
                drive = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath(f["joint_path"]), "angular")
                drive.CreateStiffnessAttr(2000.0)
                drive.CreateDampingAttr(50.0)
                drive.CreateMaxForceAttr(50.0)
                drive.CreateTargetPositionAttr(float(f["initial"]))

    def build(self):
        super().build(self.scene)
