"""Reproduce the 15 setup packages defined by the October 2026 task PDFs.

This writes package source/configuration, never simulator validation claims.
Run from the repository root, then build each package with scripts/usd_python.sh.
"""
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROBOT_ASSET = "../../shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"
PACKAGES = []
# These packages now have maintained, task-specific scenes and documentation.
# Their checked-in config and build_scene.py are the authoring source of truth;
# the old PDF bootstrap specification must not replace them on regeneration.
AUTHORED_PACKAGES = frozenset({
    "masonry_workbench", "marking_tool_preparation", "hardhat_selection",
    "auxiliary_table", "wrench_orientation",
})


def pose(position, q=None):
    return {"position": list(position), "orientation_wxyz": q or [1, 0, 0, 0]}


def quat(axis, degrees):
    a = math.radians(degrees)/2
    values = [math.cos(a), 0, 0, 0]
    values["XYZ".index(axis)+1] = math.sin(a)
    return values


class Spec:
    def __init__(self, number, folder, title, instruction, preferences):
        self.folder = folder
        self.cfg = {"task_id": number, "scene_name": folder, "title": title, "instruction": instruction,
                    "robot_asset": ROBOT_ASSET, "robot_mount": {"position": [0, -1.15, .79], "orientation_wxyz": [math.sqrt(.5), 0, 0, math.sqrt(.5)]},
                    "preview_camera": {"position": [2.8, -3.5, 2.7], "target": [0, .2, .95], "focal_length_mm": 28},
                    "physics_dt": 1/120, "objects": {}, "fixtures": {}, "regions": {}, "furniture": [],
                    "progress_regions": {}, "source": {"status": "To be built", "task_table_date": "2026-10-03",
                        "document": "PersonaRobotBench task designs", "task_number": number},
                    "coordinates": "Metres, Z up. User faces +Y: left=-X, right=+X, front=-Y, back=+Y."}
        self.personas = {key: {"name": "User "+key, "preferences": text, "preference_text": text}
                         for key, text in zip("ABC", preferences)}
        self.criteria = {key: [] for key in self.personas}
        self.goals = {key: {} for key in self.personas}
        self.notes = []
        PACKAGES.append(self)

    def table(self, name="Workbench", cx=0, cy=0, width=1.8, depth=1.2, z=.76, color="wood"):
        self.cfg["furniture"].append({"kind": "table", "name": name, "position": [cx, cy, 0], "width": width,
                                      "depth": depth, "surface": z, "color": color})

    def cube(self, name, pos, size, color="wood"):
        self.cfg["furniture"].append({"name": name, "kind": "cube", "position": pos, "size": size, "color": color})

    def tray(self, name, x, y, w, d, z, h=.06, color="teal"):
        self.cfg["furniture"].append({"name": name, "kind": "tray", "position": [x, y, z],
                                      "size": [w, d, h], "color": color})
        self.region(name, x, y, w-.03, d-.03, z)

    def region(self, name, x, y, w, d, z, marker=False):
        self.cfg["regions"][name] = {"min_xy": [x-w/2, y-d/2], "max_xy": [x+w/2, y+d/2],
                                       "surface_z": z, "height": .65, "marker": marker}

    def obj(self, name, x, y, size, shape="box", z=.76, color="blue", mass=.2, **semantics):
        self.cfg["objects"][name] = {"prim_path": "/World/Objects/"+"".join(word.title() for word in name.split("_")),
            "initial_position": [x, y, z+size[2]/2], "initial_orientation_wxyz": [1, 0, 0, 0], "size": size,
            "mass": mass, "movable": True, "shape": shape, "kind": shape, "color": color, **semantics}

    def check(self, persona, check, name=None, **kwargs):
        self.criteria[persona].append({"name": name or str(len(self.criteria[persona]))+"_"+check, "check": check, **kwargs})

    def place(self, persona, name, region, x, y, q=None, upright=True):
        size = self.cfg["objects"][name]["size"]
        q = q or [1, 0, 0, 0]
        # Exact oriented support height, including the upright pillows in Task 43.
        from scripts.task_kit import rotation
        r = rotation(q)
        half_z = sum(abs(r[2][j])*size[j]/2 for j in range(3))
        z = self.cfg["regions"][region]["surface_z"]+half_z
        self.goals[persona][name] = pose([x, y, z], q)
        self.check(persona, "on_region", name+"_in_"+region, object=name, region=region, tolerance=.018)
        if upright:
            self.check(persona, "axis", name+"_upright", object=name, axis="Z", direction=[0, 0, 1], min_cos=.98)
        self.cfg["progress_regions"].setdefault(name, [])
        if region not in self.cfg["progress_regions"][name]:
            self.cfg["progress_regions"][name].append(region)

    def keep(self, persona, name):
        self.check(persona, "unchanged", name+"_not_selected", object=name)

    def fixture(self, name, axis, pos, limits, initial=0, kind="revolute", geometry=None, **kwargs):
        root = "/World/Fixtures/"+kwargs.pop("assembly", name.title())
        self.cfg["fixtures"][name] = {"prim_path": root, "link_path": root+"/"+name.title()+"Link",
            "joint_path": root+"/Joints/"+name, "type": kind, "axis": axis, "link_initial_position": pos,
            "initial": initial, "limits": limits, "unit": "rad" if kind == "revolute" else "m",
            "mass": 1.0, "friction": 15, "damping": 5, "geometry": geometry or [], **kwargs}

    def joint(self, persona, name, value, tolerance=3):
        f = self.cfg["fixtures"][name]
        self.goals[persona][name] = {"joint_position": math.radians(value) if f["type"] == "revolute" else value}
        self.check(persona, "joint", name+"_setting", fixture=name,
                   range=[max(f["limits"][0], value-tolerance), min(f["limits"][1], value+tolerance)])


def cube(pos, size, color="metal"):
    return {"kind": "cube", "position": pos, "size": size, "color": color}


def cylinder(pos, radius, height, color="metal", axis="Z"):
    return {"kind": "cylinder", "position": pos, "radius": radius, "height": height, "color": color, "axis": axis}


def specifications():
    s = Spec(13, "book_organization", "Personalized Book Organization", "Organize my bookshelf.",
             ["Group books by topic, keeping each topic together on a shelf.",
              "Keep frequently read books at eye level and rarely read books on the high shelf.",
              "Arrange books as a neat color progression on the eye-level shelf, red through purple."])
    s.table("SortingTable", cy=-.65, width=1.7, depth=.6)
    s.cfg["robot_mount"]["position"] = [0, -1.35, .79]
    # A shallow bookcase within the G1's reach: shelves 0.40 m apart, so a hand holding a book
    # from above fits in over it, and the open top (1.06 m) is the high shelf.
    for name, z in (("low", .26), ("eye", .66), ("high", 1.06)):
        s.cube(name+"Shelf", [0, .44, z-.018], [1.5, .26, .036])
        s.region(name, 0, .44, 1.44, .22, z)
    s.cube("BookcaseBack", [0, .585, .53], [1.55, .035, 1.06])
    for x in (-.775, .775):
        s.cube("BookcaseSide"+str(x).replace(".", "").replace("-", "L"), [x, .44, .53], [.035, .30, 1.06])
    colors = ["red", "orange", "yellow", "green", "blue", "purple"]
    topics = ["fiction", "science", "history", "fiction", "science", "history"]
    for i in range(6):
        name = "book_"+str(i+1)
        s.obj(name, -.62+i*.245, -.64, [.065, .18, .235+.008*(i%3)], "book", color=colors[i],
              label=topics[i][0].upper()+str(1+i//3), topic=topics[i], frequent=i%2 == 0, visual_rank=i,
              usage="frequently read" if i%2 == 0 else "rarely read")
    for p, strategy in zip("ABC", ("topic", "frequency", "appearance")):
        s.check(p, "book_layout", "personalized_book_organization", strategy=strategy, object="book_1")
        for i in range(6):
            name = "book_"+str(i+1)
            if p == "A":
                region = ["low", "eye", "high"][i%3]
                x = -.16 if i < 3 else .16
            elif p == "B":
                region = "eye" if i%2 == 0 else "high"
                x = -.35+(i//2)*.35
            else:
                region, x = "eye", -.6+i*.24
            z = s.cfg["regions"][region]["surface_z"]+s.cfg["objects"][name]["size"][2]/2
            s.goals[p][name] = pose([x, .44, z])
            s.cfg["progress_regions"][name] = ["low", "eye", "high"]
    s.notes.append("Six rigid books instantiate three topics and an explicit red-to-purple visual order. Topic success permits any shelf assignment with contiguous groups; frequency success uses the 0.66 m eye-level shelf and the 1.06 m open top as the high shelf. Appearance selects color, one of the PDF's allowed examples.")

    s = Spec(29, "fan_adjustment", "Personalized Fan Adjustment", "Adjust the fan for me.",
             ["Aim the fan directly toward my seat, with a slight upward tilt and oscillation off.",
              "Aim the fan away from my seat for indirect circulation; keep oscillation off.",
              "Aim centrally and enable side-to-side oscillation."])
    s.table(width=1.2, depth=.75)
    s.cube("FanFoot", [0, 0, .79], [.32, .28, .06], "metal")
    s.cube("FanStand", [0, 0, 1.015], [.055, .055, .42], "silver")
    s.cube("UserSeat", [0, -1.65, .35], [.5, .45, .08], "blue")
    s.fixture("yaw", "Z", [0, 0, 1.23], [-180, 180], 60, assembly="Fan",
              geometry=[cube([0, 0, -.07], [.3, .045, .035]), cube([-.14, 0, 0], [.025, .06, .17]), cube([.14, 0, 0], [.025, .06, .17])])
    blades = [cylinder([0, 0, 0], .13, .045, "grey", "Y"), cylinder([0, -.03, 0], .025, .03, "silver", "Y")]
    for angle in (0, 60, 120):
        blades.append({**cube([0, -.025, 0], [.23, .007, .026], "blue"), "rotate_y_deg": angle})
    s.fixture("tilt", "X", [0, 0, 1.23], [-30, 30], 0, assembly="Fan", parent_fixture="yaw", parent_offset=[0, 0, 0], geometry=blades)
    s.fixture("oscillation", "Z", [.17, 0, .84], [0, 90], 45, assembly="OscillationControl",
              geometry=[cylinder([0, 0, 0], .025, .04, "orange"), cube([0, -.024, .023], [.006, .02, .005], "black")])
    for p, values in {"A": (0, -10, 0), "B": (145, 10, 0), "C": (0, 0, 90)}.items():
        for name, value in zip(("yaw", "tilt", "oscillation"), values):
            s.joint(p, name, value, 5)
    s.cfg["progress_mode"] = "fixtures"
    s.notes.append("Seat is at -Y. Direct yaw is 0 degrees; indirect yaw is 145 degrees; oscillation selector is 0/off or 90/on. Yaw and tilt are serial physical joints. The selector is an operating-mode proxy: powered airflow and automatic oscillation are not simulated.")

    s = Spec(37, "ergonomic_part_delivery", "Ergonomic Part Delivery", "Put the part on the table.",
             ["I am tall: place the heavy part on the raised stand near the back.",
              "I am tired or shorter: place the heavy part near the front edge at normal table height."])
    s.table()
    # Layout fix (2026-10-13). The 1.04 m stand stood 0.54 m from the nearest table edge, so the
    # 2.4 kg part had to be carried 0.30 m above the pelvis at the edge of reach: the carry failed
    # in 3-8 of 10 physics episodes (rounds 33 and 21-40). The stand is now a 0.10 m riser (top
    # 0.86 m) at the back left corner, 0.42 m from the stance at the table's left edge where the
    # part is picked, so the robot walks 0.37 m along the edge and sets the part down facing the
    # same way it picked it up. The expert carries an object turned to its heading and turns it
    # back as it sets it down: placing from behind the table (rounds 1-3, stand tops 0.86-0.94 m)
    # that turn was 80 degrees anticlockwise, which drove the left wrist to its limits, the
    # inverse kinematics thrashed in 6-7 of 10 CPU episodes and the part passed through the stand;
    # user B's 70-degree clockwise turn at the front never fails. The stand is still raised and
    # still at the back, as the tall user asks; its square top keeps every heading acceptable.
    s.cube("HighStand", [-.70, .42, .81], [.36, .36, .10], "metal")
    s.region("high_back", -.70, .42, .33, .33, .86, True)
    s.region("front", 0, -.38, .48, .32, .76, True)
    s.obj("metal_part", -.56, .05, [.20, .14, .10], mass=2.4, color="silver")
    s.place("A", "metal_part", "high_back", -.70, .42)
    s.place("B", "metal_part", "front", 0, -.38)
    s.notes.append("The tall-worker alternative is instantiated as a 0.86 m high rear stand (a 10 cm riser) at the back left corner; the tired/shorter-worker target is at the front of the 0.76 m table. The metal workpiece has mass 2.4 kg.")

    s = Spec(39, "cnc_unloading", "CNC Part Unloading", "Take the part out.",
             ["I am a quality inspector: handle the finished part carefully and place it on the clean illuminated inspection table.",
              "I work in assembly: place the finished part directly in the transport box."])
    # Layout fix (2026-10-13). The enclosure's side walls stood 0.33 m from the part's centre: the
    # expert carries a held object 0.12-0.18 m to the side of the body, so the extracted part was
    # dragged 8-12 cm into a wall (B, every episode of the 21-40 check). The walls now stand 0.45 m
    # from the part. The transport box stood at the back of the inspection table, 0.47 m from a
    # stance behind it after a walk round the table, with a 0.16 m rim: the carry into it failed in
    # 7-10 of 10. The box (0.10 m rim) now sits at the front right corner and the inspection area at
    # the front left, both 0.45 m from a stance at the table's front edge.
    s.table("MachineBed", cx=-.52, cy=.20, width=.84, depth=.6, z=.80, color="metal")
    s.cube("CNCBack", [-.52, .52, 1.12], [.94, .04, .68], "silver")
    s.cube("CNCLeft", [-.99, .2, 1.12], [.04, .66, .68], "silver")
    s.cube("CNCRight", [-.05, .2, 1.12], [.04, .66, .68], "silver")
    s.cube("CNCRoof", [-.52, .2, 1.47], [.98, .68, .04], "metal")
    s.table("InspectionTable", cx=.46, cy=.1, width=.85, depth=1.1, z=.76, color="white")
    s.region("inspection", .25, -.22, .40, .34, .76, True)
    s.tray("transport", .66, -.22, .40, .34, .772, .10, "orange")
    s.obj("part", -.52, .12, [.18, .14, .11], z=.80, color="silver", mass=1.5)
    s.place("A", "part", "inspection", .25, -.22)
    s.place("B", "part", "transport", .66, -.22)
    s.cfg["inspection_light"] = True
    s.cfg["careful_handling"] = {"object": "part", "persona": "A", "max_speed_m_s": .35, "max_sample_displacement_m": .10}
    s.notes.append("The CNC enclosure is stationary and open for access; machining and spindle dynamics are outside scope. The inspection surface has a dedicated light. User A additionally requires observed transfer samples with translational speed at most 0.35 m/s; direct pose fixtures check the final arrangement only.")

    s = Spec(40, "fridge_organization", "Personalized Fridge Organization", "Put away my groceries.",
             ["Store fruits on the upper shelf and drinks on the lower shelf; keep my frequently used apple and water near the front.",
              "Store fruits on the lower shelf and drinks on the upper shelf; group both snacks together at the front."])
    # Layout fix (2026-10-12). Before, the grocery table stood between the robot and the fridge
    # with a 0.315 m gap to the fridge walls, so no stance reached any shelf target (targets up to
    # 1.61 m high and 0.44 m behind the shelf front). Now the groceries sit on a low (0.42 m) cart
    # to the right of the robot's path, in a row 0.26 m apart and 0.10 m behind its near edge,
    # picked facing +X so no walk passes a table corner. The cart is low because the free hand,
    # folded at about 0.75 m while the other hand picks, swept the next item off a 0.58 m top;
    # its base plate reaches 0.14 m beyond the top on every side because the stance search keeps
    # the legs 0.18 m from it, so the hanging free arm (0.25 m sideways, 0.3 m below the pelvis)
    # clears the top edge when the robot turns at a pick, and the first pick is not made from the
    # cart's end. The robot faces an open fridge front whose two shelves stand side by side, the
    # upper (0.84 m) on the left and the lower (0.74 m) on the right, each with a front row 0.09 m
    # and a back row 0.18 m behind the shelf front and 0.11 m clear of the back wall (the front rows
    # are 0.18 m deep with the item centred, because a hand retracting after a release pushed a
    # placed item 2.5 cm toward the back and out of a 0.15 m row): nothing hangs
    # over a target or over the hands at the placing stance, every target is 0.31-0.42 m ahead of
    # the pelvis at about its height (a row 0.50 m ahead made the right hand press the held object
    # 5-11 cm into the shelf in 15 of 24 placements, a row 0.29 m ahead made it swing, and a shelf
    # at 0.86 m made it overshoot), no two
    # targets of one user are closer than 0.25 m (the hand holding an item brushed a placed item
    # 0.18 m away and knocked an apple off the shelf), no target is within 0.52 m of a side wall
    # (the elbow swept through a wall 0.15 m away, and the arms pressed on one 0.30 m away), and both shelves are below an object carried
    # at chest height (bottom 0.91 m). Stacked shelves failed: the expert lifts a held object where
    # it stands, so a shelf above the hands put the lifted object through it, a shelf over a lower
    # target blocked the descent, and stepped shelves pushed the upper targets 0.44 m or more
    # ahead, where the held object wobbled 6 cm into the shelf. Both shelves are at or above 0.74 m:
    # with the lower shelf at 0.64 m, the hand placing on its back row (0.45 m ahead, 0.07-0.14 m
    # below the pelvis) reached its wrist limits and the IK swung the arm round, leaving the item
    # upside down, in 5 of 40 lower back-row placements under physics (rounds 18-19), while
    # targets no lower than 0.04 m below the pelvis never did in 80 placements. The user's
    # semantics are unchanged.
    s.table("GroceryTable", cx=1.0, cy=-1.2, width=.5, depth=1.7, z=.42)
    s.cube("CartBase", [1.0, -1.2, .06], [.78, 1.98, .12], "metal")
    s.cube("lowerShelf", [.495, .34, .72], [1.09, .32, .04], "white")
    s.region("lower", .495, .34, 1.07, .32, .74)
    s.region("lower_front", .495, .27, 1.07, .18, .74)
    s.cube("upperShelf", [-.67, .34, .82], [.76, .32, .04], "white")
    s.region("upper", -.67, .34, .74, .32, .84)
    s.region("upper_front", -.67, .27, .74, .18, .84)
    # The side walls stand 0.52 m or more from every target: with 0.30 m the arm holding an item
    # or the hanging free arm pressed on the wall and the carry to the outer back-row targets failed.
    # The shelves stand 0.24 m apart and every lower target is 0.39 m or more from the step up to
    # the upper shelf: with 0.14 m the hand descending to the nearest lower target pressed on the
    # upper shelf's edge and the carry failed in 4 of 20 physics episodes.
    s.cube("FridgeBack", [0, .52, 1.26], [2.86, .04, 1.27], "white")
    for name, x in (("Left", -1.40), ("Right", 1.40)):
        s.cube("Fridge"+name, [x, .36, 1.26], [.06, .36, 1.27], "silver")
    # Flat boxed groceries (3 cm): a 5.5 cm sphere on its small flat support tipped over 20-26
    # degrees when set down or brushed and rolled out of grasp range on the cart, and a 5-5.5 cm
    # box pivoted 15-180 degrees in the flat-hand grasp while carried (the grasp holds only its top
    # 2 cm), so one in six placements failed; 2-3 cm items are held flat (tasks 102 and 103).
    s.obj("apple", .85, -1.85, [.08, .08, .03], "box", z=.42, color="red", label="APPLE", usage="frequent")
    s.obj("orange", .85, -1.59, [.08, .08, .03], "box", z=.42, color="orange", label="ORANGE", usage="occasional")
    s.obj("water", .85, -1.33, [.07, .07, .03], "box", z=.42, label="WATER", color="blue", usage="frequent")
    s.obj("juice", .85, -1.07, [.07, .07, .03], "box", z=.42, label="JUICE", color="orange", usage="occasional")
    s.obj("snack_a", .85, -.81, [.10, .10, .03], z=.42, label="A", color="green")
    s.obj("snack_b", .85, -.55, [.10, .10, .03], z=.42, label="B", color="purple")
    FRONT, BACK = .27, .36
    # A: fruits on the upper (left) shelf, drinks and snacks on the lower (right) shelf, the apple
    # and water at the front. B: fruits lower, drinks upper, both snacks at the front of the lower
    # shelf. Front and back items never share a column, so a hand never passes over a placed item.
    s.place("A", "apple", "upper_front", -.50, FRONT); s.place("A", "orange", "upper", -.75, BACK)
    s.place("A", "water", "lower_front", .85, FRONT); s.place("A", "juice", "lower", .60, BACK)
    s.place("A", "snack_a", "lower", .35, BACK); s.place("A", "snack_b", "lower", .10, BACK)
    s.place("B", "apple", "lower", .85, BACK); s.place("B", "orange", "lower", .10, BACK)
    # B's drinks go to the upper shelf's front row: the right hand pressed a bottle 6-9 cm into the
    # shelf in most back-row placements there, and B does not ask for them at the back.
    s.place("B", "water", "upper", -.50, FRONT); s.place("B", "juice", "upper", -.75, FRONT)
    s.place("B", "snack_a", "lower_front", .60, FRONT); s.place("B", "snack_b", "lower_front", .40, FRONT)
    for p in "AB":
        if p == "B":
            s.check(p, "near", "snacks_grouped", object="snack_a", other="snack_b", max_distance=.12)
    s.notes.append("An open-front fridge avoids an unspecified door-closing requirement. The frequently used items are explicitly the apple and water; both snacks must be at the front and adjacent for B. Shelf heights are 0.74/0.84 m, side by side (upper left, lower right). The groceries are flat boxed items 3 cm tall: punnets of fruit, juice pouches and snack bars.")

    s = Spec(41, "workout_setup", "Personalized Home Workout Setup", "Set up my workout area.",
             ["Put the mat in the room center, the bottle to its right, and both dumbbells beside the mat.",
              "Put the mat near the window, the bottle to its left, and both dumbbells on the rack."])
    s.cfg["robot_mount"]["position"] = [0, -1.25, .79]
    s.cube("Window", [.75, 1.55, 1.40], [1.15, .025, 1.10], "glass")
    for name, x in (("Left", .16), ("Right", 1.34)):
        s.cube("WindowFrame"+name, [x, 1.55, 1.40], [.035, .055, 1.18], "white")
    for name, z in (("Bottom", .825), ("Top", 1.975)):
        s.cube("WindowFrame"+name, [.75, 1.55, z], [1.215, .055, .035], "white")
    s.table("DumbbellRack", cx=-1.0, cy=.65, width=.55, depth=.45, z=.45, color="metal")
    s.region("center", -.4, .15, .78, 1.30, .0)
    s.region("window", .75, .30, .78, 1.30, .0)
    s.region("center_right", .20, .0, .22, .30, .0)
    s.region("window_left", .18, .70, .22, .30, .0)
    s.region("beside", -1.05, .15, .42, 1.0, .0)
    s.region("rack", -1.0, .65, .52, .42, .45)
    s.obj("mat", 1.0, -.90, [.65, 1.15, .02], "mat", z=.0, color="teal", mass=.6)
    s.obj("bottle", -.75, -.85, [.08, .08, .24], "bottle", z=.0, color="blue")
    s.obj("dumbbell_a", -.25, -.85, [.22, .11, .11], "dumbbell", z=.0, mass=1.5)
    s.obj("dumbbell_b", .20, -.85, [.22, .11, .11], "dumbbell", z=.0, mass=1.5)
    for p, region, x, y in (("A", "center", -.4, .15), ("B", "window", .75, .30)):
        s.place(p, "mat", region, x, y)
    s.place("A", "bottle", "center_right", .20, .0)
    s.place("B", "bottle", "window_left", .18, .70)
    s.place("A", "dumbbell_a", "beside", -1.05, -.15)
    s.place("A", "dumbbell_b", "beside", -1.05, .30)
    s.place("B", "dumbbell_a", "rack", -1.0, .53)
    s.place("B", "dumbbell_b", "rack", -1.0, .77)
    s.notes.append("The mat is a thin rigid foam proxy already laid flat; unrolling/deformation is not modeled. The default fixed pelvis cannot reach all floor locations. For floor-level placement, run with `--free-base --policy my_controller:create_policy` and provide a whole-body balance/locomotion controller; freeing the base alone does not supply balance or navigation.")

    s = Spec(42, "car_key_placement", "Personalized Car Key Placement", "Put away my keys.",
             ["Place my car keys at the center of the entry table.",
              "Place my car keys inside the small storage box in the shoe cabinet."])
    s.table("EntryTable", cx=-.33, width=.95, depth=.70)
    s.region("table_center", -.33, 0, .25, .24, .76, True)
    s.cube("ShoeCabinetShelf", [.57, .28, .55], [.45, .44, .04])
    s.cube("ShoeCabinetBack", [.57, .52, .475], [.49, .035, .95])
    s.cube("ShoeCabinetSide", [.82, .28, .475], [.035, .50, .95])
    s.cube("ShoeCabinetLeft", [.32, .28, .475], [.035, .50, .95])
    s.cube("ShoeCabinetBase", [.57, .28, .02], [.49, .44, .04])
    s.tray("key_box", .57, .28, .29, .24, .584, .11, "brown")
    s.obj("keys", -.64, -.18, [.11, .065, .012], "keys", mass=.05)
    s.place("A", "keys", "table_center", -.33, 0)
    s.place("B", "keys", "key_box", .57, .28)
    s.notes.append("The cabinet and key box are open for access. The source requires an inside-box location but does not require closing a lid or cabinet door.")

    s = Spec(43, "bed_arrangement", "Personalized Bed Arrangement", "Set up my bed.",
             ["Use two pillows side by side at the bed head; put the remaining two in the basket.",
              "Use all four pillows upright, two per side: a rear pillow at the headboard and one in front of it."])
    s.cfg["robot_mount"]["position"] = [0, -1.55, .79]
    s.cube("BedBase", [0, .48, .24], [1.55, 1.70, .48], "wood")
    s.cube("Mattress", [0, .48, .51], [1.52, 1.67, .14], "cream")
    s.cube("Headboard", [0, 1.35, .80], [1.60, .07, .90], "darkwood")
    # The raised basket must not contain/intersect the initial pillows. Give
    # it a supported end of the bench beyond all four initial pillow bounds.
    s.table("PillowBench", cx=0, cy=-.8, width=2.8, depth=.76, z=.42)
    s.tray("basket", 1.10, -.8, .49, .70, .42, .24, "brown")
    s.region("basket", 1.10, -.8, .466, .676, .42)
    s.cfg["regions"]["basket"]["height"] = .24
    s.region("head_left", -.38, .98, .65, .62, .58)
    s.region("head_right", .38, .98, .65, .62, .58)
    for i in range(4):
        s.obj("pillow_"+str(i+1), -.60+i*.40, -.80, [.38, .28, .09], "pillow", z=.42,
              color="white" if i%2 == 0 else "blue", mass=.35)
    s.place("A", "pillow_1", "head_left", -.38, 1.02)
    s.place("A", "pillow_2", "head_right", .38, 1.02)
    s.place("A", "pillow_3", "basket", 1.10, -.98)
    s.place("A", "pillow_4", "basket", 1.10, -.66)
    for i, x, y in ((1, -.38, 1.19), (2, .38, 1.19), (3, -.38, 1.02), (4, .38, 1.02)):
        region = "head_left" if x < 0 else "head_right"
        name = "pillow_"+str(i)
        s.place("B", name, region, x, y, quat("X", 72), upright=False)
        s.check("B", "axis", name+"_leaning_upright", object=name, axis="Z", direction=[0, -1, 0], min_cos=.90)
    for front, back in (("pillow_3", "pillow_1"), ("pillow_4", "pillow_2")):
        s.check("B", "near", front+"_layered", object=front, other=back, max_distance=.055)
    s.notes.append("Pillows are rigid padded boxes: A uses pillows 1/2 on the bed and 3/4 in the basket as a deterministic equivalent to choosing any two. B uses a 72-degree lean with paired front/rear placement. Deformable fabric and compressive pillow support are not modeled.")

    s = Spec(44, "window_blind", "Personalized Window Blind Adjustment", "Adjust the blind for me.",
             ["Fully raise the blind for maximum daylight and an unobstructed outside view.",
              "Fully lower the blind and set the slats to the partially open privacy angle."])
    s.cube("WindowGlass", [0, .70, 1.30], [1.22, .035, 1.12], "glass")
    for name, x in (("Left", -.65), ("Right", .65)):
        s.cube("WindowFrame"+name, [x, .66, 1.35], [.06, .12, 1.3], "white")
    # The rigid array translates into an open-bottom housing. The front panel
    # hides it when raised, while every structural panel clears the full sweep.
    s.cube("BlindValance", [0, .445, 2.51], [1.4, .04, 1.20], "white")
    s.cube("BlindRecessBack", [0, .705, 2.51], [1.4, .04, 1.20], "white")
    for name, x in (("Left", -.68), ("Right", .68)):
        s.cube("BlindRecess"+name, [x, .575, 2.51], [.04, .30, 1.20], "white")
    s.cube("BlindRecessCap", [0, .575, 3.13], [1.4, .30, .04], "white")
    s.fixture("raise", "Z", [0, .57, 1.35], [0, 1.15], .55, "prismatic", assembly="Blind",
              geometry=[cube([0, 0, -.53], [1.15, .09, .03], "silver")], counterbalanced=True)
    s.fixture("slats", "X", [0, .57, 1.35], [-75, 75], 0, assembly="Blind",
              parent_fixture="raise", parent_offset=[0, 0, 0], geometry=[cube([0, 0, 0], [1.13, .065, .014], "white")],
              slat_index=6, mass=.03, counterbalanced=True)
    for i in range(13):
        if i == 6:
            continue
        offset = -.48+i*.08
        s.fixture("slat_"+str(i), "X", [0, .57, 1.35+offset], [-75, 75], 0, assembly="Blind",
                  parent_fixture="raise", parent_offset=[0, 0, offset],
                  geometry=[cube([0, 0, 0], [1.13, .065, .014], "white")],
                  slat_index=i, mass=.03, counterbalanced=True, coupled_to_fixture="slats")
    s.joint("A", "raise", 1.15, .015)
    # User A has no preference for slat tilt when the blind is fully raised.
    s.goals["A"]["slats"] = {"joint_position": 0.0}
    s.joint("B", "raise", 0, .015)
    s.joint("B", "slats", 55, 4)
    for name, fixture in s.cfg["fixtures"].items():
        if fixture.get("coupled_to_fixture"):
            s.goals["A"][name] = {"joint_position": 0.0}
            s.joint("B", name, 55, 4)
    s.cfg["progress_mode"] = "fixtures"
    s.notes.append("Raise travel is 1.15 m and the privacy slat setting is 55 degrees. Thirteen physical slats rotate about their own horizontal hinges. The central `slats` joint remains the tilt control; twelve follower joints use force-limited angular drives whose targets follow its measured angle before each physics step and on reset, representing a 1:1 tilt linkage. Raising translates the full rigid array into an oversized, open-bottom upper housing: thin front/back/side panels and a cap clear its entire raise/tilt sweep. The housing sides meet the window frame. This deliberate storage-recess abstraction does not model cords or slat compression/stacking. A's slat tilt is unconstrained when fully raised. Idealized counterbalance suppresses link gravity; external contacts can still back-drive the raise joint, so stable holding requires measured runtime validation.")

    s = Spec(82, "masonry_workbench", "Personalized Masonry Workbench Setup", "Set up my workbench.",
             ["Place both tiles flat on the left, the trowel on the right, and the material box at the back.",
              "Place both tiles flat on the right, the trowel on the left, and the material box at the front."])
    s.table()
    s.cube("ShelterRoof", [0, .7, 2.4], [2.2, 1.3, .06], "grey")
    s.region("left", -.57, .1, .50, .82, .76)
    s.region("right", .57, .1, .50, .82, .76)
    s.region("front", 0, -.41, .48, .30, .76)
    s.region("back", 0, .41, .48, .30, .76)
    s.obj("tile_a", -.42, -.40, [.20, .20, .025], color="cream", mass=.55)
    s.obj("tile_b", -.13, -.07, [.20, .20, .025], color="terracotta", mass=.55)
    s.obj("trowel", .35, -.38, [.24, .10, .065], "trowel", color="silver", mass=.25)
    s.obj("material_box", .14, .12, [.24, .19, .17], color="grey", mass=1.0)
    for p, region, x in (("A", "left", -.57), ("B", "right", .57)):
        s.place(p, "tile_a", region, x, -.12)
        s.place(p, "tile_b", region, x, .20)
        s.place(p, "trowel", "right" if p == "A" else "left", -x, .03)
        s.place(p, "material_box", "back" if p == "A" else "front", 0, .41 if p == "A" else -.41)
    s.notes.append("Directional regions are defined from the worker facing +Y. Progress counts each of the four objects once when settled in a valid region for either worker's layout, regardless of active persona.")

    s = Spec(83, "marking_tool_preparation", "Personalized Carpenter Marking Tool Preparation", "Prepare my marking tools.",
             ["Put the carpenter's pencil and straight ruler in the tray; leave the marker and square at their original positions.",
              "Put the marker and carpenter's square in the tray; leave the pencil and ruler at their original positions."])
    s.table()
    s.tray("tray", 0, .34, .74, .40, .772, .05)
    s.obj("pencil", -.58, -.30, [.23, .018, .018], "pencil", color="yellow", mass=.015)
    s.obj("ruler", -.15, -.30, [.32, .038, .01], "ruler", color="silver", mass=.10)
    s.obj("marker", .28, -.30, [.20, .025, .025], "marker", color="black", mass=.03)
    s.obj("square", .60, -.30, [.22, .16, .018], "square", color="silver", mass=.15)
    for p, chosen in (("A", ("pencil", "ruler")), ("B", ("marker", "square"))):
        for i, name in enumerate(chosen):
            s.place(p, name, "tray", -.18 if i == 0 else .17, .34)
        for name in set(s.cfg["objects"])-set(chosen):
            s.keep(p, name)
    s.cfg["progress_mode"] = "tools_in_tray"
    s.notes.append("Exactly the preferred pair must be in the tray. The unselected tools must stay within 8 mm and 2 degrees of their original poses. Persona-independent progress counts any settled tools in the tray, capped at two.")

    s = Spec(84, "hardhat_selection", "Personalized Construction Worker Hardhat Selection", "Bring me my hardhat.",
             ["My hardhat size is S: put the S hardhat in the pickup tray and leave L where it started.",
              "My hardhat size is L: put the L hardhat in the pickup tray and leave S where it started."])
    s.table()
    s.tray("pickup", 0, .33, .56, .43, .772, .045)
    s.obj("hardhat_s", -.45, -.28, [.29, .24, .17], "hardhat", color="yellow", label="S", mass=.30, size_label="S")
    s.obj("hardhat_l", .45, -.28, [.32, .265, .185], "hardhat", color="yellow", label="L", mass=.34, size_label="L")
    s.place("A", "hardhat_s", "pickup", 0, .33)
    s.keep("A", "hardhat_l")
    s.place("B", "hardhat_l", "pickup", 0, .33)
    s.keep("B", "hardhat_s")
    s.cfg.update(progress_mode="delivery_stages", initial_surface_z=.76)
    s.notes.append("Both hardhats use the same dome/brim design at different sizes with visible S/L labels. Progress is 0.5 for observed elevation above the source surface and 1 for stable delivery of either size. Elevation is a pickup proxy, not contact-force proof of grasping.")

    s = Spec(85, "auxiliary_table", "Personalized Woodworking Auxiliary Table Height", "Set the auxiliary table to my usual height.",
             ["Set my auxiliary table to the low 0.68 m preset and keep the wood block supported.",
              "Set my auxiliary table to the high 1.04 m preset and keep the wood block supported."])
    s.cube("TableFoot", [0, 0, .05], [.65, .55, .10], "metal")
    # Hollow telescoping guide leaves clearance for the 70 mm moving column.
    for name, x in (("Left", -.053), ("Right", .053)):
        s.cube("Guide"+name, [x, 0, .32], [.016, .122, .55], "silver")
    for name, y in (("Front", -.053), ("Back", .053)):
        s.cube("Guide"+name, [0, y, .32], [.09, .016, .55], "silver")
    s.fixture("height", "Z", [0, 0, .68], [0, .36], .18, "prismatic", counterbalanced=True,
              geometry=[cube([0, 0, -.025], [.65, .5, .05], "wood"), cube([0, 0, -.23], [.07, .07, .40], "silver")])
    s.obj("wood_block", 0, 0, [.20, .14, .10], z=.86, color="wood", mass=.25)
    for p, value in (("A", 0), ("B", .36)):
        s.joint(p, "height", value, .01)
        s.goals[p]["wood_block"] = pose([0, 0, .68+value+.05])
        s.check(p, "table_supported", "wood_block_supported", object="wood_block", fixture="height")
    s.cfg.update(progress_mode="table_height", table_base_height=.68, table_top_size=[.65, .50], height_presets=[0, .36])
    s.notes.append("The tabletop starts at 0.86 m, between 0.68/1.04 m presets. A passive prismatic joint and hollow telescoping guide represent lift assistance. The idealized counterbalance only suppresses gravity on the moving link; payload weight can still back-drive the joint, and no payload-compensating brake is implemented. Stable holding at a preset therefore remains a runtime validation requirement. The wood block must remain upright with its entire footprint supported on the moving tabletop; progress measures distance toward either preset while supported.")

    s = Spec(86, "wrench_orientation", "Personalized Maintenance Wrench Orientation", "Put the wrench within my reach.",
             ["Put the wrench flat at the marked pickup point with its handle pointing left.",
              "Put the wrench flat at the same pickup point with its handle pointing right."])
    s.table()
    s.region("pickup", 0, -.37, .49, .22, .76, True)
    s.obj("wrench", -.51, .16, [.29, .075, .025], "wrench", color="silver", mass=.35)
    s.place("A", "wrench", "pickup", 0, -.37, quat("Z", 180))
    s.place("B", "wrench", "pickup", 0, -.37)
    for p, direction in (("A", [-1, 0, 0]), ("B", [1, 0, 0])):
        s.check(p, "axis", "handle_direction", object="wrench", axis="X", direction=direction, min_cos=math.cos(math.radians(10)))
    s.cfg.update(progress_mode="wrench_stages", initial_surface_z=.76)
    s.notes.append("The working end is a visibly open jaw at local -X; the marked grip/handle is local +X. Both personas share the exact reference center. Direction tolerance is 10 degrees. Progress ignores handle direction and credits common elevation/delivery stages.")



TASK_LOGIC = '''"""Task definitions and geometry-only or measured-runtime scoring."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.setup_task_logic import SetupTaskLogic, plan as _plan
_logic = SetupTaskLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS, CRITERIA = _logic.root, _logic.config, _logic.personas, _logic.criteria
read_config = _logic.read_config
initial_state = _logic.initial_state
reference_state = _logic.reference_state
make_observation = _logic.make_observation
evaluate = _logic.evaluate
rotation = _logic.rotation
def plan(persona):
    return _plan(_logic, persona)
'''

BUILD = '''"""Build the task's shared initial scene and direct persona reference layouts."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.setup_task_scene import SetupBuilder
HERE = Path(__file__).resolve().parent
builder = SetupBuilder(HERE)
apply_reference = builder.apply_reference
if __name__ == "__main__":
    builder.build()
'''

ISAAC = '''"""G1 joint-action adapter with measured object/fixture velocities."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.setup_task_isaac import SetupPersonalizedTask
from task_logic import ROOT
class PersonalizedTask(SetupPersonalizedTask):
    def __init__(self, persona="A"):
        super().__init__(ROOT, persona)
'''

STATE = '''"""USD state reader; coupled joints are read in their parent frame."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.setup_task_logic import state_from_stage as _read
from task_logic import CONFIG
def state_from_stage(stage):
    return _read(stage, CONFIG)
'''


def write_packages():
    from scripts.task_preview_docs import with_task_previews
    robot = json.loads((ROOT/"tasks/wine_bottle/config/robot.json").read_text())
    for s in PACKAGES:
        if s.folder in AUTHORED_PACKAGES:
            print("Preserved maintained task package:", s.folder)
            continue
        root = ROOT / "tasks" / s.folder
        (root/"config").mkdir(parents=True, exist_ok=True)
        (root/"scenes").mkdir(exist_ok=True)
        for name, value in (("task", s.cfg), ("personas", s.personas), ("success_criteria", s.criteria),
                            ("reference_goals", s.goals), ("robot", robot)):
            (root/"config"/(name+".json")).write_text(json.dumps(value, indent=2)+"\n")
        for name, value in (("task_logic.py", TASK_LOGIC), ("build_scene.py", BUILD), ("isaac_task.py", ISAAC), ("scene_state.py", STATE)):
            (root/name).write_text(value)
        (root/"run_task.py").write_text('from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom scripts.persona_task_runner import main\nif __name__ == "__main__":\n    main()\n')
        (root/"plan_task.py").write_text('import argparse\nimport json\nfrom task_logic import PERSONAS, plan\np = argparse.ArgumentParser()\np.add_argument("--persona", choices=tuple(PERSONAS), default="A")\nif __name__ == "__main__":\n    print(json.dumps(plan(p.parse_args().persona), indent=2))\n')
        (root/"validate.py").write_text('from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom scripts.setup_task_validate import validate\nif __name__ == "__main__":\n    validate(Path(__file__).resolve().parent)\n')
        persona_text = "\n".join("- **"+p+":** "+v["preferences"] for p, v in s.personas.items())
        readme = f'''# Task {s.cfg["task_id"]}: {s.cfg["title"]}

Shared instruction: **“{s.cfg["instruction"]}”** The initial scene and instruction are identical for every persona.

{persona_text}

## Build and inspect

From the repository root:

```bash
bash scripts/usd_python.sh tasks/{s.folder}/build_scene.py
bash scripts/usd_python.sh tasks/{s.folder}/validate.py
bash scripts/isaac_python.sh tasks/{s.folder}/run_task.py --persona A --mode inspect
bash scripts/isaac_python.sh tasks/{s.folder}/run_task.py --persona B --mode simulate --headless --steps 240
```

Open `scenes/{s.folder}_g1.usda` for the shared initial scene, or `scenes/goal_<persona>.usda` for directly authored example outcomes. Reference layouts are not robot rollouts. Keep the repository together: the scene references the existing G1 assets in `tasks/shared_desk/assets/vendor/` and the shared Python helpers in `scripts/`.

## Evaluation and assumptions

{chr(10).join(s.notes)}

Success checks the selected persona's complete arrangement, fixture limits, object separation, and—at runtime—measured final velocities below 0.015 m/s and 0.1 rad/s. Offline reference checks require `evaluate(state, persona, require_contacts=False)` and report `offline_geometry_only`. Missing measured velocities cannot pass runtime evaluation. Support is checked geometrically; contact-force and grasp sensors are not configured. The runtime final-velocity check is a single sample, not proof of stability over a time window.

All distances are metres and Z is up. The user faces +Y, so left/right are -X/+X and front/back are -Y/+Y. Sizes, placements and numeric tolerances instantiate the qualitative PDF design and are configurable in `config/`. Initial/reference configurations and persona-independent progress are tested without requiring Isaac Sim. Robot reachability and completed manipulation remain unverified; no trained controller is included.

An external policy returns `{{"joint_targets_rad": {{"joint_name": value}}, "done": false}}` from `step(observation, dt)`. Task observations include persona preferences, object poses and semantics, fixture joint values, and G1 state. Start a simulation with `--policy module:factory` to supply that controller.
'''
        (root/"README.md").write_text(with_task_previews(readme, root))
    print("Generated", sum(s.folder not in AUTHORED_PACKAGES for s in PACKAGES), "setup task packages")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    specifications()
    write_packages()
