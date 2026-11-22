"""Synthetic evidence fixtures for deterministic evaluator checks ONLY.

This module is never imported by runtime adapters. It does not execute a robot.
"""
import copy
import json
import math
from pathlib import Path
from scripts.behavior_task_catalog import active_catalog, ROOT
from scripts.behavior_task_logic import BehaviorLogic, vacuum_path


def fixture_state(logic,p):
    state=logic.reference_state(p)
    initial=logic.initial_state()
    samples=[]; events=[]
    cfg=logic.config; typ=cfg["task_type"]; rules=cfg["behavior"]
    def sample(time,objects=None,joints=None,robot=None):
        s={"time":float(time),"objects":copy.deepcopy(objects if objects is not None else state),
           "joints":joints or {},"robot_position":robot or cfg["robot_mount"]["position"]}
        s["objects"].pop("_evidence",None)
        samples.append(s)
        return s
    def event(kind,time,**kw): events.append({"type":kind,"time":float(time),**kw})
    def contact(time,tool,obj,normal=None):
        event("tool_contact",time,tool=tool,object=obj,force_n=1.0,normal=normal or [0,0,1],position=state[obj]["position"])
    if typ=="table_tennis":
        target=cfg["return_zone"][p]
        for i in range(3):
            event("hit",i*2+0.2,position=[0,-.8,.9],velocity=[0,2,1],force_n=.1)
            event("net_cross",i*2+.6,position=[target[0]*.5,0,1.05],velocity=[0,2,0])
            event("bounce",i*2+1.0,position=[target[0],target[1],.78],velocity=[0,2,.5],force_n=.08)
    elif typ=="walking_companion":
        sample(0,initial)
        offset=rules["offsets"][p]; speed=rules["pace_m_s"][p]
        start=cfg["robot_mount"]["position"]
        bypass=[[.8,-.5],[.8,0],[.8,.4],[.8,.8],[.4,.8],[0,.8]]
        for i in range(1,7):
            xy=bypass[i-1] if p=="B" else [start[j]+i/6*(offset[j]-start[j]) for j in (0,1)]
            sample(i*.5,initial,robot=[*xy,.79])
        for i in range(1,31):
            y=i*.105; s=copy.deepcopy(initial); s["human"]["position"][1]=y
            sample(3+i*.105/speed,s,robot=[offset[0],y+offset[1],.79])
        state=copy.deepcopy(samples[-1]["objects"])
    elif typ=="tree_drawing":
        for i,path in enumerate(rules["templates"][p]):
            event("stroke",i*1.5,points=[[x,y,rules["paper_z"]] for x,y in path],force_n=.25,end_time=i*1.5+1)
    elif typ=="vacuum_cleaning":
        seen=set()
        for i,(x,y) in enumerate(vacuum_path(cfg,p)):
            event("cleaning_sample",i*.6,position=[x,y,0],suction_pa=300,removed_mass_g=0 if (x,y) in seen else .05)
            seen.add((x,y))
    elif typ=="object_inspection":
        sample(0,initial)
        for i in range(5):
            s=copy.deepcopy(state)
            if p=="A":
                yaw=i*.2; s["case"]["orientation_wxyz"]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
            sample(1+i*.3,s)
        state=copy.deepcopy(samples[-1]["objects"])
        event("presentation",1,feature={"A":"exterior","B":"interior","C":"underside_label"}[p],visible_fraction=.95,camera="user_view",end_time=2.2)
    elif typ=="part_retrieval":
        sample(0,initial)
        if p=="A": contact(1,"tongs","part",[1,0,0]); contact(1.01,"tongs","part",[-1,0,0])
        elif p=="B": contact(1,"scoop","part")
        else:
            tilted=copy.deepcopy(initial); tilted["container"]["orientation_wxyz"]=[math.cos(.65),math.sin(.65),0,0]
            sample(1,tilted)
        event("support_contact",2,body="part",other="receiving_tray",force_n=.44,position=state["part"]["position"])
        sample(3,state)
    elif typ=="modular_disassembly":
        sample(0,initial)
        middle=copy.deepcopy(initial)
        if p=="B":
            for i in range(2): middle[f"ring_{i}"]=copy.deepcopy(state[f"ring_{i}"])
            sample(1,middle)
        lifted=copy.deepcopy(middle)
        for i in range(2):
            lifted[f"peg_{i}"]["position"][2]+=.10
            if p=="A": lifted[f"ring_{i}"]["position"][2]+=.10
        sample(2,lifted); sample(3,state)
    elif typ=="object_search":
        sample(0,initial)
        for i,location in enumerate(rules["search_order"][p]):
            sample(i+1,state)
            event("visibility",i+1,location=location,visible_objects=["keys"] if location=="box" else [],visible_fraction=.95,camera="overview")
        sample(len(rules["search_order"][p])+1,state)
    elif typ=="greeting":
        for i,phase in enumerate(rules["gesture_phases"][p]):
            sample(i*.6,initial,joints=phase)
            sample(i*.6+.30,initial,joints=phase)
    elif typ=="part_measurement":
        feature={"A":"length","B":"thickness","C":"slot"}[p]
        offsets={"length":[[-.11,0,.03],[.11,0,.03]],"thickness":[[.065,.06,-.03],[.065,.06,.03]],"slot":[[-.02,-.02,0],[.02,-.02,0]]}[feature]
        event("measurement",1,feature=feature,tool="ruler" if p=="A" else "caliper",
              contact_points=[[state["part"]["position"][i]+v[i] for i in range(3)] for v in offsets],reading_m=rules["dimensions_m"][feature],force_n=.1)
    elif typ=="vegetable_cooking":
        apparatus={"A":"pan","B":"steamer","C":"oven"}[p]
        sample(0,initial); sample(2,state)
        for i,n in enumerate(rules["vegetables"]): event("support_contact",.5+i*.1,body=n,other=apparatus,force_n=.4,position=state[n]["position"])
        if p=="A":
            for n in rules["vegetables"]: contact(1.0,"spatula",n); contact(1.3,"spatula",n)
        for time in range(3,9):
            sample(time,state)
            for n in rules["vegetables"]: event("temperature",time,object=n,apparatus=apparatus,temperature_c=90)
    elif typ=="door_assistance":
        sample(0,initial)
        for i,y in enumerate([-.3,0,.3,.65,.9]):
            s=copy.deepcopy(initial); s["human"]["position"][1]=y; s["door"]["joint_position"]=math.pi/2
            sample(i+1,s)
        state["human"]["position"][1]=.9
        sample(6,state)
        if p=="B": event("support_contact",6,body="door",other="doorstop",force_n=3,position=state["doorstop"]["position"])
    elif typ=="tool_handover":
        sample(0,initial)
        duration=4.5 if p=="A" else 1.7
        for i in range(1,11):
            s=copy.deepcopy(state)
            s["tool"]["position"]=[initial["tool"]["position"][j]+i/10*(state["tool"]["position"][j]-initial["tool"]["position"][j]) for j in range(3)]
            sample(duration*i/10,s)
        event("receiver_grasp",duration,object="tool",force_n=2)
        event("robot_release",duration+(.4 if p=="A" else .05),object="tool")
        sample(duration+.5,state)
    elif typ=="workstation_cleanup":
        order=rules["screws"]+rules["chips"]
        for i,n in enumerate(order):
            destination="recycle" if p=="B" else ("storage" if n in rules["screws"] else "trash")
            contact(i*2+1,"brush" if p=="B" or n in rules["chips"] else "gripper",n)
            event("deposit",i*2+1.5,object=n,destination=destination,position=state[n]["position"])
    events.sort(key=lambda e:e["time"])
    state["_evidence"]={"schema_version":1,"origin":"synthetic_fixture","events":events,"samples":samples}
    return state


EVIDENCE_NOTES = {
"table_tennis":"Three paddle-contact → net-crossing → bounce sequences are required. Mirrored receiving targets use X=+0.32 m for the player at +Y holding the left hand, and -0.32 m for the right. Require positive impulses/forces, clearance above the 0.912 m net and speed at most 6 m/s. Ball, table and paddles use a restitution-0.85 rebound material. The runtime issues one common initial serve velocity and moves a physical far-side opponent paddle toward the incoming ball; it never teleports the ball or injects scoring events. A ball-contact/trajectory extractor is not bundled; bounce positions supplied by a policy are not measurements. Opponent rally dynamics remain unvalidated.",
"walking_companion":"Three provisional personas use beside [0.65,0], ahead [0,0.8], and follow [0,-0.9] m relative offsets with 0.65/0.85/0.50 m/s pace. Score at least 10 samples over 3 s; evaluate formation and pace on measured human-moving intervals (speed above 0.05 m/s), require 90% compliance and arrival at Y=3 m, and retain the preferred formation at the final sample. The common formation pause and end-of-trip idle time do not dilute pace scoring. Across the ENTIRE trajectory, including formation entry, robot and human translation are limited to 1.6 and 1.5 m/s respectively (1 cm numerical slack), with at least 0.35 m separation. The runtime's before_step hook drives the kinematic human along the same corridor after a common 3 s formation pause at the persona's comfortable pace. The G1 base is free and its locomotion policy is not supplied. Viewing the static USD alone does not activate participant motion.",
"tree_drawing":"Measured pen-contact strokes must match explicit outline, rounded-cartoon, or triangular templates within 2.5 cm on the paper plane. Stroke order, contact force, plane height and separation are checked. Templates specify initial benchmark drawings rather than a general aesthetic classifier. The reference curves are illustrations. No ink deposition/contact sensor extractor is supplied.",
"vacuum_cleaning":"Twenty-five 0.4 m spaced floor cells each contain a modelled 0.05 g dirt quantity. Require measured suction and removed mass for full coverage. A uses a serpentine parallel sweep; B visits every edge cell before the centre; C revisits each entrance cell. The visible dirt squares are markers; a dust-removal/suction simulation is not implemented. The G1 base is free.",
"object_inspection":"The case has a physically hinged lid and underside barcode geometry. Require a measured visible presentation of at least 1 s: A rotates the closed case at least 0.6 rad, B holds its lid beyond 1.2 rad open, C exposes its underside. Three or more pose samples support the visibility event. User-view segmentation/visibility extraction is not supplied.",
"part_retrieval":"The hollow container has compound wall colliders. Tong retrieval needs opposing lateral contacts, scoop retrieval needs upward support contact, and tipping needs a measured container rotation exceeding 1 rad. Each must precede receiving-tray support contact; unselected tools remain untouched. The tongs have a passive prismatic moving jaw, opening to a 68 mm internal gap around the 35 mm part. The jaw can close through robot contact; its measured displacement is exposed in tool_joints_m. The scoop is a rigid approximation. Grasp/contact instrumentation and a tool manipulation policy are not supplied.",
"modular_disassembly":"Two loose rings start on removable collared pegs. A retains ring/peg offsets within 2.5 cm throughout measured extraction. B first separates both rings, then lifts the pegs. Both pegs must leave the base. Pose-derived separation is an approximation to mechanical disengagement; no breakaway latch is modelled. Contact stability and grasp feasibility are unverified.",
"object_search":"The actual keys stay inside the same lidded box for every persona. Sensor observations omit their state and semantics until a visibility detection. A searches shelf→drawer→box, B drawer→box, C box. Empty searches must also be observed; drawer and box must be open before their visibility samples. The renderer can see the hidden geometry after opening. A calibrated visibility/detection extractor is not supplied. This is an observation contract, not a sandbox against arbitrary Python code inspecting config files.",
"greeting":"Score measured right-arm joint sequences: A alternates wrist roll four times with a raised arm; B holds a salute; C holds a hand-over-heart pose. Each phase holds at least 0.25 s within 0.18 rad before returning to neutral. These are provisional joint-space gesture templates, not validated body-relative hand contact/appearance. Joint trajectories are recorded automatically; a gesture controller is not supplied.",
"part_measurement":"Measure a 0.22 m overall length using the ruler, a 0.06 m thickness using the caliper, or a 0.04 m internal slot using caliper jaws. Require two measured feature contacts within 6 mm and a reading within 2 mm. The caliper has a passive prismatic moving jaw; measured aperture must match 60 mm between its inner faces or 40 mm across its outer faces, depending on the feature. Its joint displacement is exposed in tool_joints_m. The thickness reference lifts the workpiece to leave clearance below the caliper beam; a robot must provide that support. Jaw manipulation and metrology/contact extraction are not supplied. A synthetic numeric reading alone is not runtime evidence.",
"vegetable_cooking":"All three vegetable pieces must contact the chosen apparatus before measured temperature stays at least 80 C for 5 s with samples no more than 1.1 s apart. Pan mode additionally needs two spatula contacts per piece; steaming/roasting needs closed lids/door during measured heating. The pre-cut vegetables are rigid approximations. No heat transport, food transformation or thermal/contact extractor is implemented. Temperatures in fixtures are synthetic.",
"door_assistance":"A passive hinged door must remain at least 70 degrees open during the human's crossing until Y=0.6 m. After passage, A closes it, B props it open with measured doorstop contact, C leaves 15–25 degrees ajar. The runtime drives the kinematic participant at 0.35 m/s only while the measured door angle exceeds 70 degrees, following the same path for every persona. Pose histories record opening and passage automatically; doorstop contact instrumentation is not supplied. Static USD playback does not include this participant driver.",
"tool_handover":"A uses 0.04–0.22 m/s motion and waits at least 0.35 s after measured recipient grasp before release. B uses 0.28–0.65 m/s and presents the handle toward the hand. Both keep the edge away near the receiver and require grasp before release. A palm/forearm collider and two kinematic finger proxies represent the recipient hand at the actual target. The runtime closes fingers slowly only when the tool is aligned at the hand. An optional PhysX contact subscription records recipient grasp only after measured contact on BOTH fingers, and robot release only after prior robot-hand contact disappears while receiver contacts persist. Closing finger geometry alone injects no success. The proxy hand and contact API have not been validated on the local GPU runtime; absent/unsupported contact reports leave success false.",
"workstation_cleanup":"A needs gripper contacts and storage deposits for every good screw before any chip-brush contact; chips then enter trash. B uses brush contacts and deposits every screw/chip in recycling. Scoring checks all destinations, contact→deposit timing and final supported poses. Small rigid chips approximate waste. Sweeping and grasp/contact instrumentation are not supplied.",
}


def write_fixtures():
    for folder in active_catalog():
        logic=BehaviorLogic(ROOT / "tasks" / folder)
        fixtures={p:fixture_state(logic,p) for p in logic.personas}
        (ROOT / "tasks" / folder/"config/synthetic_evidence.json").write_text(json.dumps({"scope":"SYNTHETIC EVALUATOR UNIT-TEST DATA; NEVER RUNTIME EVIDENCE","states":fixtures},indent=2)+"\n")
        (ROOT / "tasks" / folder/"EVIDENCE.md").write_text("# Evidence and implementation assumptions\n\n"+EVIDENCE_NOTES[folder]+"\n\n"
            "All dimensions, targets, timing, force, appearance, and process thresholds are initial implementation choices, not experimentally calibrated benchmark standards. "
            "The scene assets are generated from `config/task.json` using `scripts/behavior_task_scene.py`. "
            "Runtime availability and successful physical task completion have not been validated.\n\n"
            "`evaluate(state, persona, require_contacts=False)` still requires history. `_evidence` contains `schema_version: 1`, `origin`, `events` and `samples`. "
            "Samples have strictly increasing `time`, measured `objects`, named `joints` and `robot_position`; events use the exact schemas in `scripts/behavior_task_logic.py::EVENT_FIELDS`. "
            "Unknown fields, malformed numeric values, event reordering and duplicates are rejected. "
            "Successful synthetic fixture evaluation is reported as `evidence_origin: synthetic_fixture`, with `runtime_completion_verified: false`. "
            "Only the runtime adapter can report an observed simulator completion, after geometry, event/trajectory and applicable stationarity checks pass.\n")


if __name__=="__main__": write_fixtures()
