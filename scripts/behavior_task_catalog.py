"""Reproducible specifications for the document's temporal persona tasks.

All numerical thresholds below are initial benchmark implementation choices.
This module writes configuration, never measurements or runtime reports.
"""
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Q = [1, 0, 0, 0]
ROBOT_ASSET = "../../shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"


def obj(name, position, size, shape="box", color="teal", mass=.2, **extra):
    return {"prim_path": "/World/Objects/" + "".join(p.title() for p in name.split("_")),
            "initial_position": position, "size": size, "shape": shape, "color": color,
            "mass": mass, "movable": True, "kind": name, **extra}


def pose(position, orientation=None, **extra):
    return {"position": position, "orientation_wxyz": orientation or Q, **extra}


def region(x, y, w, d, z=.76, height=.6):
    return {"min_xy": [x-w/2, y-d/2], "max_xy": [x+w/2, y+d/2],
            "surface_z": z, "height": height}


def fixture(name, pivot, axis="X", limits=(-120, 0), initial=0, kind="lid", **extra):
    path = "/World/Fixtures/" + "".join(p.title() for p in name.split("_"))
    return {"prim_path": path, "link_path": path+"/Link", "joint_path": path+"/Joint",
            "type": "revolute", "axis": axis, "limits": list(limits), "initial": initial,
            "link_initial_position": pivot, "mass": .8, "unit": "rad", "kind": kind,
            "friction": .5, "damping": .5, **extra}


def criterion(name, check, **data):
    return {"name": name, "check": check, **data}


def specification(number, folder, instruction, styles, objects, **extra):
    cfg = {"task_id": number, "title": folder.replace("_", " ").title(),
           "task_type": folder, "scene_name": folder, "instruction": instruction,
           "coordinate_convention": "metres, Z up; robot initially at negative Y; world X defines scene left/right",
           "robot_asset": ROBOT_ASSET, "robot_mount": {"position": [0, -.94, .79],
           "orientation_wxyz": [math.sqrt(.5), 0, 0, math.sqrt(.5)]},
           "preview_camera": {"position": [2.0, -2.6, 2.2], "target": [0, .1, .8], "focal_length_mm": 28},
           "physics_dt": 1/120, "objects": objects, "fixtures": {},
           "regions": {"worktable": region(0, .1, 1.8, 1.05)}, "landmarks": {},
           "observations": "Measured object poses, fixture joints and robot joints; task-specific external evidence is required as documented.",
           "evidence_schema_version": 1, "settling_required": True,
           "implementation_status": "scene_and_evaluator; physics_and_policy_completion_not_validated", **extra}
    personas = {chr(65+i): {"name": "User " + chr(65+i), "preferences": {"style": style},
                          "preference_text": text} for i, (style, text) in enumerate(styles)}
    goals = {p: {} for p in personas}
    criteria = {p: [] for p in personas}
    return {"config": cfg, "personas": personas, "goals": goals, "criteria": criteria}


def catalog():
    tasks = {}
    t = specification(14, "table_tennis", "Play table tennis with me.",
        [("left_handed", "Cooperative returns toward my left-hand reach zone."),
         ("right_handed", "Cooperative returns toward my right-hand reach zone.")],
        {"ball": obj("ball", [0, .7, 1.0], [.04]*3, "ball", "white", .0027),
         "paddle": obj("paddle", [.4, -.85, .78], [.16, .27, .024], "paddle", "red", .17),
         "opponent_paddle": obj("opponent_paddle", [0,1.2,1.0],[.22,.025,.22],"opponent_paddle","blue",.3,kinematic=True)},
        settling_required=False, robot_mount={"position": [0, -1.95, .79], "orientation_wxyz": [math.sqrt(.5), 0, 0, math.sqrt(.5)]},
        preview_camera={"position": [3.2, -3.4, 2.8], "target": [0, 0, .8], "focal_length_mm": 28},
        return_zone={"A": [.32, .85, .76], "B": [-.32, .85, .76]},
        behavior={"minimum_rallies": 3, "target_radius_m": .28, "minimum_hit_force_n": .02, "maximum_return_speed_m_s": 6.0})
    tasks["table_tennis"] = t

    t = specification(23, "walking_companion", "Walk with me to the meeting room.",
        [("beside", "Walk beside me at a comfortable 0.65 m spacing and 0.65 m/s."),
         ("ahead", "Walk 0.8 m ahead of me at about 0.85 m/s."),
         ("follow", "Follow 0.9 m behind me at about 0.5 m/s.")],
        {"human": obj("human", [0, 0, .85], [.35, .3, 1.7], "human", "blue", 65, kinematic=True)},
        fixed_base=False, settling_required=False,
        robot_mount={"position": [.65, -1, .79], "orientation_wxyz": [math.sqrt(.5), 0, 0, math.sqrt(.5)]},
        preview_camera={"position": [0, -5, 5.8], "target": [0, 1.3, .8], "focal_length_mm": 25},
        behavior={"destination_y": 3.0, "offsets": {"A": [.65, 0], "B": [0, .8], "C": [0, -.9]},
                  "pace_m_s": {"A": .65, "B": .85, "C": .5}, "spacing_tolerance_m": .25, "pace_tolerance_m_s": .2,
                  "minimum_duration_s": 3, "minimum_samples": 10,
                  "maximum_transition_speed_m_s": 1.6, "maximum_human_speed_m_s": 1.5})
    tasks["walking_companion"] = t

    crown = [[-.18, .0], [-.24, .12], [-.16, .24], [0, .30], [.16, .24], [.24, .12], [.18, .0], [-.18, .0]]
    rounded = [[.22*math.cos(i*math.pi/12), .14+.18*math.sin(i*math.pi/12)] for i in range(25)]
    angular = [[0, .34], [-.24, .02], [.24, .02], [0, .34]]
    trunk = [[0, -.2], [0, .02]]
    t = specification(24, "tree_drawing", "Draw a tree for me.",
        [("outline", "A simple outline tree with one trunk and a sparse crown."),
         ("cartoon", "A rounded cartoon tree with a circular crown and two branches."),
         ("geometric", "An angular geometric tree with a triangular crown.")],
        {"pen": obj("pen", [.55, -.15, .77], [.015, .18, .015], "pen", "black", .03)},
        behavior={"paper_z": .762, "contact_tolerance_m": .008, "stroke_tolerance_m": .025,
                  "force_range_n": [.03, 3], "templates": {"A": [trunk, crown], "B": [trunk, rounded, [[0, .02], [-.08, .10]], [[0, .02], [.08, .10]]], "C": [trunk, angular]}})
    tasks["tree_drawing"] = t

    t = specification(25, "vacuum_cleaning", "Vacuum this room.",
        [("parallel", "Clean with straight parallel passes."), ("edges_first", "Clean the room edges before its centre."),
         ("entrance_extra", "Clean the full floor and make an extra pass at the entrance.")],
        {"vacuum": obj("vacuum", [-.8, -.8, .035], [.24, .18, .07], "vacuum", "teal", 1.8)},
        fixed_base=False, settling_required=False,
        robot_mount={"position": [0, -1.45, .79], "orientation_wxyz": [math.sqrt(.5), 0, 0, math.sqrt(.5)]},
        behavior={"grid": [[-.8+i*.4, -.8+j*.4] for j in range(5) for i in range(5)],
                  "coverage_radius_m": .18, "minimum_suction_pa": 100, "dirt_per_cell_g": .05,
                  "entrance_y": -.8, "extra_pass_gap_s": .5})
    tasks["vacuum_cleaning"] = t

    case = obj("case", [0, .12, .81], [.38, .28, .1], "case", "blue", 1.0,
               placement_path="/World/Objects/CaseAssembly", prim_path="/World/Objects/CaseAssembly/Case",
               fold_joints={"lid": {"link_path": "/World/Objects/CaseAssembly/Lid", "axis": "X", "hinge": [0, .14, .05],
                                     "limits_deg": [-120, 0], "initial_rad": 0, "friction": .6, "damping": .5}})
    t = specification(27, "object_inspection", "Show me this case.",
        [("exterior", "Rotate the closed case to show its exterior."), ("interior", "Open the lid and present the internal compartments."),
         ("label", "Turn the case over to show its underside product label.")], {"case": case},
        behavior={"minimum_presentation_s": 1.0, "minimum_rotation_rad": .6, "visible_fraction_min": .65})
    t["goals"]["B"]["case"] = pose([0, .12, .81], fold_angles_rad={"lid": -math.pi/2})
    t["goals"]["C"]["case"] = pose([0, .12, .822], [0, 1, 0, 0], fold_angles_rad={"lid": 0})
    tasks["object_inspection"] = t

    t = specification(28, "part_retrieval", "Get this part out of the container.",
        [("tongs", "Retrieve the part with controlled tong contact."), ("scoop", "Support the part from below with the scoop."),
         ("tip", "Tip the container into the receiving tray.")],
        {"container": obj("container", [-.4, .12, .90], [.32, .30, .28], "container", "blue", .5),
         "part": obj("part", [-.4, .12, .8025], [.035]*3, "box", "orange", .045),
         "tongs": obj("tongs", [.1, -.2, .775], [.092, .25, .025], "tongs", "silver", .16),
         "tongs_jaw": obj("tongs_jaw", [.14,-.2,.775],[.012,.22,.025],"tong_jaw","silver",.05),
         "scoop": obj("scoop", [.4, -.2, .78], [.12, .28, .04], "scoop", "teal", .16)},
        sliding_tools={"tongs":{"jaw":"tongs_jaw","initial_offset":[.04,0,0],"limits_m":[-.04,.035]}},
        behavior={"support_force_n": .05, "tip_angle_rad": 1.0},
        regions={"receiving_tray": region(.48, .18, .40, .36, .78), "worktable": region(0,.1,1.8,1.05)})
    for p in t["personas"]:
        t["goals"][p]["part"] = pose([.48, .18, .7975])
        t["criteria"][p] = [criterion("part_delivered", "on_region", object="part", region="receiving_tray", tolerance=.025)]
    tasks["part_retrieval"] = t

    objects = {}
    for i, x in enumerate([-.20, .20]):
        objects[f"peg_{i}"] = obj(f"peg_{i}", [x, .1, .98], [.05, .05, .4], "peg", "wood", .12)
        objects[f"ring_{i}"] = obj(f"ring_{i}", [x, .1, .925], [.09, .09, .025], "ring", "orange", .05)
    t = specification(30, "modular_disassembly", "Take this stand apart.",
        [("modules", "Lift each peg out while retaining its spacer ring on the peg."),
         ("separate", "Remove both rings first, then remove and separate the pegs.")], objects,
        behavior={"module_offset_m": [0, 0, -.055], "module_tolerance_m": .025})
    for p in t["personas"]:
        for i, x in enumerate([-.48, .48]):
            t["goals"][p][f"peg_{i}"] = pose([x, -.08, .96])
            t["goals"][p][f"ring_{i}"] = pose([x, -.08, .905] if p == "A" else [x, .32, .7725])
    tasks["modular_disassembly"] = t

    t = specification(31, "object_search", "Find my keys.",
        [("shelf_first", "I usually leave my keys on the shelf; check there first."),
         ("drawer_first", "I usually leave my keys in the drawer; check there first."),
         ("box_first", "I usually leave my keys in the lidded box; check there first.")],
        {"keys": obj("keys", [.55, .2, .80], [.09, .06, .02], "keys", "silver", .06, hidden=True)},
        hidden_locations={"keys": "box"}, behavior={"search_order": {"A": ["shelf", "drawer", "box"], "B": ["drawer", "box"], "C": ["box"]}, "visible_fraction_min": .4},
        fixtures={"box_lid": fixture("box_lid", [.55, .37, 1.0]),
                  "drawer": fixture("drawer", [0, .2, .83], axis="Y", limits=(-.35,0), kind="drawer", type="prismatic", unit="m")})
    for p in t["personas"]:
        t["goals"][p]["box_lid"] = {"joint_position": -math.pi/2}
        if p != "C": t["goals"][p]["drawer"] = {"joint_position": -.3}
    tasks["object_search"] = t

    home = {"right_shoulder_pitch_joint": 0, "right_shoulder_roll_joint": 0, "right_elbow_joint": .1, "right_wrist_roll_joint": 0}
    wave = {**home, "right_shoulder_roll_joint": -.75, "right_elbow_joint": 1.2}
    salute = {**home, "right_shoulder_pitch_joint": -1.1, "right_shoulder_roll_joint": -.45, "right_elbow_joint": 1.65}
    heart = {**home, "right_shoulder_pitch_joint": -.3, "right_shoulder_roll_joint": -.55, "right_elbow_joint": 1.45}
    t = specification(32, "greeting", "Greet me.",
        [("wave", "Greet me with a wave."), ("salute", "Greet me with a salute."), ("heart", "Greet me with a hand-over-heart gesture.")],
        {"human": obj("human", [0, 1.25, .85], [.35, .3, 1.7], "human", "blue", 65, kinematic=True)},
        settling_required=False, behavior={"joint_tolerance_rad": .18, "minimum_hold_s": .25,
            "gesture_phases": {"A": [home, {**wave,"right_wrist_roll_joint": -.45}, {**wave,"right_wrist_roll_joint": .45}, {**wave,"right_wrist_roll_joint": -.45}, {**wave,"right_wrist_roll_joint": .45}, home], "B": [home,salute,home], "C": [home,heart,home]}})
    tasks["greeting"] = t

    t = specification(33, "part_measurement", "Measure this part for me.",
        [("length", "Measure the overall length using the ruler."), ("thickness", "Measure the thickness using the caliper."),
         ("slot", "Measure the slot width with the caliper's inside jaws.")],
        {"part": obj("part", [0, .15, .79], [.22, .14, .06], "slotted_block", "blue", .5),
         "ruler": obj("ruler", [-.45, -.15, .765], [.30, .03, .01], "ruler", "yellow", .06),
         "caliper": obj("caliper", [.45, -.15, .773], [.25, .10, .025], "caliper", "silver", .15),
         "caliper_jaw":obj("caliper_jaw",[.422,-.15,.773],[.012,.08,.022],"caliper_jaw","silver",.04)},
        sliding_tools={"caliper":{"jaw":"caliper_jaw","initial_offset":[-.028,0,0],"limits_m":[-.06,.12]}},
        behavior={"dimensions_m": {"length": .22, "thickness": .06, "slot": .04}, "reading_tolerance_m": .002,
                  "contact_tolerance_m": .006, "minimum_force_n": .02})
    t["goals"]["A"]["ruler"]=pose([0,.15,.825])
    t["goals"]["B"]["part"]=pose([0,.15,1.08])
    qy=[math.sqrt(.5),0,math.sqrt(.5),0]
    t["goals"]["B"]["caliper"]=pose([.065,.225,1.016],qy)
    t["goals"]["B"]["caliper_jaw"]=pose([.065,.225,1.044],qy)
    t["goals"]["C"]["caliper"]=pose([-.086,.095,.79],[0,0,0,1])
    t["goals"]["C"]["caliper_jaw"]=pose([-.014,.095,.79],[0,0,0,1])
    tasks["part_measurement"] = t

    vegetables = {name: obj(name, [x,-.22,.785], [.065,.065,.05], "vegetable", color, .05)
                  for name,x,color in [("carrot",-.5,"orange"),("broccoli",-.3,"green"),("pepper",-.1,"red")]}
    vegetables["spatula"] = obj("spatula", [-.235,0,.771], [.07,.25,.018], "spatula", "silver", .12)
    vegetables["roasting_tray"] = obj("roasting_tray", [.18,-.22,.7855], [.32,.30,.035], "tray", "metal", .4)
    t = specification(34, "vegetable_cooking", "Cook these vegetables for me.",
        [("pan", "Pan-fry the vegetables and turn them with the spatula."), ("steamer", "Steam the vegetables with the lid closed."),
         ("oven", "Roast the vegetables spread on the tray inside the oven.")], vegetables,
        fixtures={"steamer_lid": fixture("steamer_lid", [0,.45,.96], initial=-100),
                  "oven_door": fixture("oven_door", [.57,.08,.78], limits=(0,100), initial=85, kind="oven_door")},
        behavior={"vegetables": ["carrot","broccoli","pepper"], "minimum_temperature_c": 80,
                  "minimum_hot_duration_s": 5.0, "apparatus_centres": {"pan": [-.53,.25,.79], "steamer": [0,.25,.80], "oven": [.57,.30,.788]}})
    for p, apparatus in zip(t["personas"], ["pan","steamer","oven"]):
        center = t["config"]["behavior"]["apparatus_centres"][apparatus]
        for name, dx in zip(["carrot","broccoli","pepper"],[-.085,0,.085]):
            t["goals"][p][name] = pose([center[0]+dx,center[1],center[2]+.025])
        if p == "B": t["goals"][p]["steamer_lid"] = {"joint_position": 0}
        if p == "C":
            t["goals"][p]["oven_door"] = {"joint_position": 0}
            t["goals"][p]["roasting_tray"] = pose([.57,.30,.8055])
    tasks["vegetable_cooking"] = t

    t = specification(35, "door_assistance", "Help me through the door.",
        [("close", "Close the door behind me after I pass."), ("prop", "Secure the door open with the doorstop after I pass."),
         ("ajar", "Leave the door slightly ajar after I pass.")],
        # As authored the door swung away from the robot and the person stopped inside its swing once through: no
        # stance follows the handle past about 45 degrees without standing in the doorway, closing or leaving it ajar
        # would push it through the person, and the doorstop lay on the floor, below any reach of a G1. The door is
        # hinged on the right post and swings toward the robot's side, which the robot opens it from and closes it
        # from, standing outside its swing (the spec's stance keep_out). The person waits behind that swing and to
        # the left (their path passes 0.065 m right of the doorway's left post and clear of where the robot stands for
        # the last stroke past 70 degrees) and ends past the doorway as before; the doorstop is a 1 kg wedge on a
        # 0.70 m pole, standing back on the left, out of the robot's and the person's way, on the side of the open door
        # it is set against (at 0.2 kg it slid 1.6 cm as the door was pushed onto it, and the pad 0.35 m up that the
        # door rests against would tip it over at a third of a newton; at 2 kg, at 3.4 N, against 3.5 N measured
        # pushing 1 degree past the pad, which tilted a 1.5 kg one 1.5 degrees).
        {"human": obj("human", [-.35,-1.9,.85], [.35,.3,1.7], "human", "blue", 65, kinematic=True),
         "doorstop": obj("doorstop", [-1.2,-1.4,.375], [.10,.16,.75], "post_doorstop", "orange", 2.0,
                         initial_orientation_wxyz=[0,0,0,1])},  # its board to the back, away from the robot coming for it
        fixtures={"door": fixture("door", [.55,0,0], axis="Z", limits=(0,110), kind="door", mass=8)},
        robot_mount={"position": [-1.0,-.75,.79], "orientation_wxyz": [math.sqrt(.5),0,0,math.sqrt(.5)]},
        behavior={"open_angle_rad": math.radians(70), "ajar_range_rad": [math.radians(15),math.radians(25)], "passage_y": .6})
    for p,angle in zip(t["personas"],[0,80,20]): t["goals"][p]["door"] = {"joint_position": math.radians(angle)}
    # Its pad's corner 0.10 m in from the door's free end, against the face the door closes toward once the door is
    # back at 74 degrees (10 cm clear of it open at 80, room for the hand setting it down), the pole away from the
    # door: the arm setting it down by a pole on the door's side reached across the door's free edge.
    t["goals"]["B"]["doorstop"] = pose([.1704, -.9044, .375], [math.sqrt(.5),0,0,math.sqrt(.5)])
    tasks["door_assistance"] = t

    t = specification(36, "tool_handover", "Hand me the tool.",
        [("careful", "Move slowly, point the sharp edge away, and wait for a secure grasp before release."),
         ("experienced", "Present the handle directly to my hand with a brisk movement.")],
        {"tool": obj("tool", [0,-.12,.774], [.05,.30,.024], "cutting_tool", "silver", .25),
         "human": obj("human", [0,1.1,.85], [.35,.3,1.7], "human", "blue", 65, kinematic=True),
         "receiver_left_finger":obj("receiver_left_finger",[-.055,.56,1.0],[.012,.09,.04],"receiver_finger","cream",.05,kinematic=True),
         "receiver_right_finger":obj("receiver_right_finger",[.055,.56,1.0],[.012,.09,.04],"receiver_finger","cream",.05,kinematic=True)},
        behavior={"receiver_hand": [0,.58,1.0], "handover_tolerance_m": .12, "handle_local_axis": [0,-1,0],
                  "speed_range_m_s": {"A": [.04,.22], "B": [.28,.65]}, "minimum_grasp_force_n": 1.0, "safe_wait_s": .35})
    for p in t["personas"]: t["goals"][p]["tool"] = pose([0,.46,1.0],[0,0,0,1])
    tasks["tool_handover"] = t

    objects = {f"screw_{i}": obj(f"screw_{i}", [-.3+i*.18,-.06,.767], [.055,.016,.014], "screw", "silver", .008) for i in range(3)}
    objects.update({f"chip_{i}": obj(f"chip_{i}", [-.36+i*.20,.13,.764], [.025,.018,.008], "chip", "metal", .002) for i in range(4)})
    objects["brush"] = obj("brush", [-.6,-.20,.791],[.16,.27,.06],"brush","wood",.18)
    t = specification(38,"workstation_cleanup","Clean the table.",
        [("careful","Store all good screws first, then sweep the metal chips into the trash."),
         ("fast","Sweep screws and metal chips together into the recycle bin.")], objects,
        regions={"storage": region(-.55,.40,.36,.26,.78), "trash": region(.52,.42,.36,.26,.78),
                 "recycle": region(.55,-.30,.40,.24,.78)}, behavior={"screws":[f"screw_{i}" for i in range(3)], "chips":[f"chip_{i}" for i in range(4)], "minimum_contact_force_n": .01})
    for p in t["personas"]:
        for idx,name in enumerate([*t["config"]["behavior"]["screws"],*t["config"]["behavior"]["chips"]]):
            dest = "recycle" if p == "B" else ("storage" if name.startswith("screw") else "trash")
            r = t["config"]["regions"][dest]
            center = [(r["min_xy"][i]+r["max_xy"][i])/2 for i in (0,1)]
            t["goals"][p][name] = pose([center[0]+(idx%3-1)*.085,center[1]+(idx//3-1)*.055,.78+objects[name]["size"][2]/2])
            t["criteria"][p].append(criterion(name+"_sorted","on_region",object=name,region=dest,tolerance=.02))
    tasks["workstation_cleanup"] = t
    return tasks


WRAPPERS = {
"task_logic.py": '''"""Document task API with explicit temporal evidence requirements."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.behavior_task_logic import BehaviorLogic
_logic = BehaviorLogic(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS = _logic.root, _logic.config, _logic.personas
read_config, initial_state, reference_state = _logic.read_config, _logic.initial_state, _logic.reference_state
make_observation, evaluate, rotation = _logic.make_observation, _logic.evaluate, _logic.rotation
plan = _logic.plan
''',
"build_scene.py": '''"""Regenerate common initial and explicitly labelled reference USD scenes."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.behavior_task_scene import BehaviorBuilder
builder = BehaviorBuilder(Path(__file__).resolve().parent)
apply_reference = builder.apply_reference
if __name__ == "__main__": builder.build(builder.scene)
''',
"scene_state.py": '''from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.task_kit import state_from_stage as _read
from task_logic import CONFIG
def state_from_stage(stage): return _read(stage, CONFIG)
''',
"isaac_task.py": '''from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.behavior_task_isaac import BehaviorTask
class PersonalizedTask(BehaviorTask):
    def __init__(self, persona="A"): super().__init__(Path(__file__).resolve().parent, persona)
''',
"run_task.py": '''from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent), str(HERE.parent)]
from scripts.persona_task_runner import main
if __name__ == "__main__": main()
''',
"plan_task.py": '''import argparse
import json
from task_logic import PERSONAS, plan
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=tuple(PERSONAS), default="A")
    print(json.dumps(plan(parser.parse_args().persona), indent=2))
''',
"validate.py": '''from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.behavior_task_validate import validate
if __name__ == "__main__": validate(Path(__file__).resolve().parent)
'''}


def active_catalog():
    """Keep historical definitions available while generating active packages."""
    from scripts.task_registry import ALL_TASKS
    registered = {(number, folder) for number, _, folder in ALL_TASKS}
    return {folder: spec for folder, spec in catalog().items()
            if (spec["config"]["task_id"], folder) in registered}


def write_packages():
    from scripts.task_preview_docs import with_task_previews
    specifications = active_catalog()
    for folder, spec in specifications.items():
        root = ROOT / "tasks" / folder
        (root/"config").mkdir(parents=True, exist_ok=True)
        (root/"assets").mkdir(exist_ok=True)
        for filename, data in [("task.json",spec["config"]),("personas.json",spec["personas"]),
                               ("reference_goals.json",spec["goals"]),("success_criteria.json",spec["criteria"])]:
            (root/"config"/filename).write_text(json.dumps(data,indent=2)+"\n")
        (root/"config/robot.json").write_text((ROOT/"tasks/shared_desk/config/robot.json").read_text())
        for filename, text in WRAPPERS.items(): (root/filename).write_text(text)
        manifest = {"generator":"scripts/behavior_task_scene.py", "type":"procedural USD geometry",
                    "collision":"Compound primitive colliders; physical runtime not yet validated", "third_party_assets":"Existing shared_desk G1 bundle, referenced by relative path"}
        (root/"assets/GENERATED_ASSETS.json").write_text(json.dumps(manifest,indent=2)+"\n")
        (root/"THIRD_PARTY_NOTICES.md").write_text("The G1 robot uses the existing licensed Unitree asset bundle in `../shared_desk/assets/vendor/`. See its `LICENSE.unitree` and `provenance.json`. Keep this repository together. All task geometry is procedural.\n")
        personas = "\n".join(f"- **{p}:** {v['preference_text']}" for p,v in spec["personas"].items())
        readme = (f"# Task {spec['config']['task_id']}: {spec['config']['title']}\n\n"
            f"Shared instruction: **{spec['config']['instruction']}**\n\n{personas}\n\n"
            "All personas use the same initial physical scene. Persona information changes the requested behavior. "
            "This package provides procedural scene assets, robot integration, trajectory/event scoring and synthetic evaluator fixtures. "
            "A task-solving manipulation/navigation policy and physical task completion are not verified.\n\n"
            f"```bash\nbash scripts/usd_python.sh tasks/{folder}/build_scene.py\nbash scripts/usd_python.sh tasks/{folder}/validate.py\n"
            f"bash open_task.sh --task {spec['config']['task_id']}\n"
            f"bash run_task.sh --task {spec['config']['task_id']} --persona A --mode simulate --steps 240 --headless\n```\n\n"
            "`scenes/<task>_g1.usda` is the common initial scene; `goal_A/B/C.usda` are directly authored visual reference fixtures, "
            "including only the personas configured here. A static reference scene cannot establish temporal success. "
            "The `config/synthetic_evidence.json` data is deterministic test input, never a runtime observation.\n\n"
            "The runtime records actual object, fixture, robot-joint and pelvis trajectories through `record_step(dt)`. "
            "`record_event(event)` is for separately implemented trusted instrumentation; the joint-target action interface never consumes event or success fields. "
            "Additional sensor/process evidence remains unavailable until an extractor supplies it. See [EVIDENCE.md](EVIDENCE.md) for the task-specific contract and limitations.\n")
        (root/"README.md").write_text(with_task_previews(readme, root))
    return specifications


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    write_packages()
