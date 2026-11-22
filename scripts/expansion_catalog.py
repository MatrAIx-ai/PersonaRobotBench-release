"""Expansion task designs, including adopted tasks 25, 30, 33, 34 and 89.

Generation writes only this extension's source/config files. Mechanical poses
and placement criteria are explicit design choices, not measured user data.
"""
from scripts.expansion_task_support import ExpansionSpec, write_specs
from scripts.setup_task_generate import cube, cylinder, pose, quat


TASKS = [
    (95, "mirror_adjustment", "mirror_adjustment"),
    (96, "curtain_positioning", "curtain_positioning"),
    (97, "pet_feeding_setup", "pet_feeding_setup"),
    (98, "laundry_airer_setup", "laundry_airer_setup"),
    (99, "serving_cart_setup", "serving_cart_setup"),
    (100, "monitor_adjustment", "monitor_adjustment"),
    (101, "microphone_positioning", "microphone_positioning"),
    (25, "document_camera_setup", "document_camera_setup"),
    (89, "presentation_kit_preparation", "presentation_kit_preparation"),
    (104, "bench_vise_setup", "bench_vise_setup"),
    (33, "drill_press_setup", "drill_press_setup"),
    (34, "inspection_turntable_setup", "inspection_turntable_setup"),
    (30, "socket_set_preparation", "socket_set_preparation"),
]


def spec(number, folder, title, instruction, preferences, domain):
    s = ExpansionSpec(number, folder, title, instruction, preferences)
    s.cfg["domain"] = domain
    s.notes.append("The profiles define explicit mechanical and geometric setup preferences. "
                   "They do not assert measured comfort, lighting, sound quality or process performance.")
    return s


def fixture_settings(s, persona, **values):
    for name, value in values.items():
        s.joint(persona, name, value,
                tolerance=.008 if s.cfg["fixtures"][name]["type"] == "prismatic" else 3)


def circular_bowl(color):
    return [cylinder([0, 0, -.0275], .10, .010, color),
            {"kind": "ring", "position": [0, 0, .005], "radius": .092,
             "height": .055, "thickness": .012, "color": color}]


def hollow_column(s, name, center, width, height, wall=.012):
    """Square sleeve with a real open bore for a telescoping rigid link."""
    x,y,z=center
    for i,side in enumerate([-1,1]):
        s.cube(name+"X"+str(i),[x+side*(width-wall)/2,y,z],[wall,width,height],"silver")
        s.cube(name+"Y"+str(i),[x,y+side*(width-wall)/2,z],[width-2*wall,wall,height],"silver")


def home_office_specifications():
    result = []
    s = spec(95, "mirror_adjustment", "Adjustable Vanity Mirror", "Adjust the mirror for me.",
             ["Set the mirror low and tilt it upward for my seated grooming position.",
              "Raise the mirror and keep it vertical for my standing grooming position."], "home")
    s.table("Vanity", width=1.25, depth=.75)
    s.cube("MirrorFoot", [0, .10, .785], [.38, .30, .05], "metal")
    # The inner shaft retains 20 mm of guide overlap even at full travel.
    # Its lowest end stays 10 mm above the solid foot at minimum height.
    hollow_column(s,"MirrorColumn",[0,.10,.965],.08,.31)
    s.fixture("height", "Z", [0, .10, 1.15], [0, .28], .12, kind="prismatic",
              assembly="Mirror",geometry=[cube([0, 0, -.16], [.04, .04, .34], "silver")])
    s.fixture("tilt", "X", [0, .10, 1.15], [-30, 15], 8, assembly="Mirror",
              parent_fixture="height", parent_offset=[0, 0, 0],
              geometry=[cube([0, -.15, 0], [.46, .045, .38], "metal"),
                        cube([0, -.174, 0], [.41, .003, .33], "silver"),
                        cube([0,-.075,0],[.03,.15,.03],"silver")])
    fixture_settings(s, "A", height=0, tilt=-20)
    fixture_settings(s, "B", height=.26, tilt=0)
    s.notes.append("The silver face is a rigid visual proxy; reflection quality and facial visibility are not scored. "
                   "The vertical slide and tilt hinge are physical joints; pose tolerances are 8 mm and 3 degrees.")
    result.append(s)

    s = spec(96, "curtain_positioning", "Sliding Curtain Privacy", "Set the curtains for me.",
             ["Open both curtain panels fully to admit daylight.",
              "Open the left panel but close the right panel for side privacy.",
              "Close both panels for privacy."], "home")
    s.cube("WindowSill", [0, .04, .43], [2.5, .18, .08], "wood")
    s.cube("WindowHeader", [0, .04, 1.83], [3.4, .12, .06], "wood")
    for i, x in enumerate([-.84, .84]):
        s.cube("WindowPost"+str(i), [x, .04, 1.12], [.045, .10, 1.35], "wood")
    s.cube("WindowPane", [0, .10, 1.12], [1.62, .015, 1.30], "glass")
    for name, x, limits, initial, color in [("left", -.40, [-.85, 0], -.20, "blue"),
                                           ("right", .40, [0, .85], .20, "teal")]:
        s.fixture(name, "X", [x, -.02, 1.12], limits, initial, kind="prismatic",
                  geometry=[cube([0, 0, 0], [.79, .022, 1.30], color),
                            cube([0, -.026, -.10], [.05, .035, .14], "silver")])
    fixture_settings(s, "A", left=-.85, right=.85)
    fixture_settings(s, "B", left=-.85, right=0)
    fixture_settings(s, "C", left=0, right=0)
    s.notes.append("Curtains are rigid sliding-panel approximations on constrained rails. "
                   "At full opening the panel edges clear the entire 1.62 m window; the 3.4 m rail spans both parked panels. "
                   "The evaluator checks opening fractions through slide positions, not fabric dynamics or optical privacy.")
    result.append(s)

    s = spec(97, "pet_feeding_setup", "Pet Feeding Station", "Set up the feeding station.",
             ["Put the food bowl on the left and water on the right on the floor mat for my small pet.",
              "Use the raised feeder for my larger pet, with water on the left and food on the right."], "home")
    s.cube("FloorMat", [0, -.10, .006], [.95, .40, .012], "darkgreen")
    s.cube("RaisedFeederTop", [0, .48, .30], [.90, .38, .04], "wood")
    for i, x in enumerate([-.36, .36]):
        s.cube("FeederLeg"+str(i), [x, .48, .14], [.06, .30, .28], "wood")
    s.region("mat", 0, -.10, .88, .34, .012)
    s.region("raised", 0, .48, .84, .32, .32)
    # Curl the fingers inside the hollow bowl before the floor approach.
    for name, x, color in [("food", -.35, "orange"), ("water", .35, "blue")]:
        s.obj(name, x, -.63, [.20, .20, .065], "bowl", z=0, color=color, mass=.25,
              role=name+" bowl", grasp_tcp_target_local=[0, 0, .05], grasp_max_closure=.3,
              floor_grasp_closure=.8, geometry=circular_bowl(color))
    s.place("A", "food", "mat", -.24, -.10)
    s.place("A", "water", "mat", .24, -.10)
    s.place("B", "food", "raised", .24, .48)
    s.place("B", "water", "raised", -.24, .48)
    for p, left, right in [("A", "food", "water"), ("B", "water", "food")]:
        s.check(p, "left_of", "bowl_order", object=left, other=right, min_gap=.15, max_dy=.03)
    s.notes.append("Only empty bowl setup is modelled. No animal behaviour, food portioning or health outcome is simulated. "
                   "The floor mat and raised platform provide actual rigid support surfaces.")
    result.append(s)

    s = spec(98, "laundry_airer_setup", "Folding Drying Rack", "Prepare the drying rack.",
             ["Open only the right wing; keep the left wing folded upright to save space.",
              "Open both wings horizontally for a large laundry load."], "home")
    for i, x in enumerate([-.18, .18]):
        s.cube("RackFoot"+str(i), [x, .05, .025], [.07, .85, .05], "metal")
        s.cube("RackLeg"+str(i), [x, .05, .52], [.035, .035, 1.0], "silver")
    for i, y in enumerate([-.42, .52]):
        s.cube("CentralRail"+str(i), [0, y, 1.03], [.46, .025, .025], "silver")
    for i, x in enumerate([-.20, -.10, 0, .10, .20]):
        s.cube("CentralRod"+str(i), [x, .05, 1.03], [.012, .94, .012], "silver")
    for name, side in [("left_wing", -1), ("right_wing", 1)]:
        geometry=[cube([side*.24, y, 0], [.48, .025, .025], "silver") for y in [-.47, .47]]
        geometry += [cube([side*x, 0, 0], [.012, .94, .012], "silver") for x in [.08, .18, .28, .38, .47]]
        s.fixture(name, "Y", [side*.25, .05, 1.03], [0, 90] if side<0 else [-90, 0],
                  55 if side<0 else -55, geometry=geometry, friction=12)
    fixture_settings(s, "A", left_wing=90, right_wing=0)
    fixture_settings(s, "B", left_wing=0, right_wing=0)
    s.notes.append("Physical hinge angles define compact versus full-width preparation. "
                   "No cloth, drying process or load capacity is claimed. Wing bars and frame use compound rigid colliders.")
    result.append(s)

    s = spec(99, "serving_cart_setup", "Serving Cart Arrangement", "Prepare the serving cart.",
             ["Keep both drinks on the upper shelf for quick access and the snack on the lower shelf.",
              "Keep the upper shelf clear as a serving workspace; put both drinks and the snack below."], "home")
    s.table("LoadingTable", cx=-.95, cy=.10, width=.62, depth=.70)
    for tier, z in [("Lower", .38), ("Upper", .82)]:
        s.cube(tier+"Shelf", [.30, .20, z-.02], [.88, .54, .04], "wood")
        s.region(tier.lower(), .30, .20, .82, .48, z)
    for i, (x,y) in enumerate([(-.11,-.03),(.71,-.03),(-.11,.43),(.71,.43)]):
        s.cube("CartPost"+str(i), [x,y,.46], [.025,.025,.84], "metal")
        s.cfg["furniture"].append({"name":"Caster"+str(i),**cylinder([x,y,.055],.055,.025,"black","X")})
    s.obj("juice", -1.08, .10, [.075,.075,.24], "bottle", color="orange", role="juice bottle")
    s.obj("water", -.85, .10, [.075,.075,.24], "bottle", color="blue", role="water bottle")
    s.obj("snack", -.96, -.12, [.16,.11,.07], "box", color="yellow", label="SNACK")
    for p in "AB":
        for name,x in [("juice",.08),("water",.30)]:
            s.place(p,name,"upper" if p=="A" else "lower",x,.27)
        s.place(p,"snack","lower",.53,.15)
    s.notes.append("The cart is a stationary fixture with visible shelves and wheels; navigation and wheel rolling are outside scope. "
                   "Both drink bottles and the snack must fit fully on their selected shelf. No liquids are simulated.")
    result.append(s)

    s = spec(100, "monitor_adjustment", "Articulated Monitor Viewing", "Position the monitor for me.",
             ["Face the screen directly toward my seated position with a slight upward tilt.",
              "Turn the screen toward the collaborator on my right, keeping a slight upward tilt.",
              "Face the screen forward and tilt it farther upward for my standing review."], "office")
    s.table("OfficeDesk", width=1.5, depth=.85)
    s.cube("MonitorFoot",[0,.20,.785],[.44,.28,.05],"metal")
    s.cube("MonitorPost",[0,.20,.94],[.05,.05,.27],"silver")
    s.fixture("yaw","Z",[0,.20,1.30],[-60,60],-25,assembly="Monitor",
              geometry=[cube([0,0,-.1125],[.035,.035,.225],"silver"),
                        cube([0,-.0775,0],[.04,.155,.035],"silver"),
                        cylinder([0,-.16,0],.014,.09,"metal","X")])
    s.fixture("tilt","X",[0,.02,1.30],[-30,15],10,assembly="Monitor",
              parent_fixture="yaw",parent_offset=[0,-.18,0],
              geometry=[cube([0,0,0],[.64,.045,.38],"black"),
                        cube([0,-.024,0],[.59,.004,.33],"blue"),
                        cube([-.16,-.027,.06],[.17,.002,.02],"white"),
                        cube([.10,-.027,-.06],[.25,.002,.015],"teal")])
    fixture_settings(s,"A",yaw=0,tilt=-5)
    fixture_settings(s,"B",yaw=35,tilt=-5)
    fixture_settings(s,"C",yaw=0,tilt=-22)
    s.notes.append("This task changes articulated yaw and tilt on a fixed-height mount, distinct from task74's monitor/riser placement. "
                   "Display content is decorative; screen readability and ergonomic outcomes are not inferred.")
    result.append(s)

    s = spec(101, "microphone_positioning", "Microphone Stand Position", "Set up the microphone.",
             ["Use a low forward-facing microphone for my seated recording.",
              "Raise the microphone and face it forward for my standing presentation.",
              "Use the low height and turn the microphone toward the speaker on my left."], "office")
    s.cube("StandFoot",[0,.15,.035],[.62,.52,.07],"black")
    hollow_column(s,"StandColumn",[0,.15,.50],.07,.93)
    s.fixture("height","Z",[0,.15,1.00],[0,.5],.20,kind="prismatic",
              assembly="Microphone",geometry=[cylinder([0,0,-.29],.016,.60,"silver")])
    s.fixture("yaw","Z",[0,.15,1.00],[-65,65],20,assembly="Microphone",
              parent_fixture="height",parent_offset=[0,0,0],
              geometry=[cylinder([0,-.10,.04],.025,.24,"black","Y"),
                        {"kind":"sphere","position":[0,-.25,.04],"size":[.075,.09,.075],"color":"grey"},
                        cube([0,0,.02],[.075,.08,.04],"metal")])
    fixture_settings(s,"A",height=.03,yaw=0)
    fixture_settings(s,"B",height=.46,yaw=0)
    fixture_settings(s,"C",height=.03,yaw=-40)
    s.notes.append("Only stand height and microphone heading are evaluated. No audio stream, beam pattern, amplification or recording quality is modelled.")
    result.append(s)

    s = spec(25, "document_camera_setup", "Document Camera Work Surface", "Set up the document camera.",
             ["Use the overhead view with the page centered on the viewing mat; leave the specimen on its source tray.",
              "Use the oblique camera view with the specimen centered on the mat; leave the page on its source tray."], "office")
    s.table("DemoDesk", width=1.6, depth=.95)
    # Layout fix (2026-10-11). The camera head hangs below a hinge (lens down at 0 degrees) and swings
    # toward the user for the oblique view, so its lower end is the handle, grasped from the front like
    # a door (about 0.21 m from the desk edge at 1.17 m). Pivoting about its own centre, the old head had
    # no free edge to grasp, and the hand stopped at the housing. The arm reaches the hinge from the
    # right, so no static camera part is over the viewing base: carries cross it at chest height,
    # below the head (lowest point about 1.15 m); forks over the mat made the planner lift objects
    # above them and lower them through the head. The viewing base is 4 cm high and 0.28 m from the
    # desk edge to its centre (a 1 cm mat at 0.24 m before), so the hand sets the page down higher
    # and closer: from the left tray the mat centre was at the edge of the arm's reach and often out
    # of reach under physics. Both source trays sit 0.225 m from the desk edge (0.535 m before). The
    # page is a 0.18 x 0.24 m stack, 2.2 cm thick: placing the 4 mm card took the left hand 2.4 cm
    # into the desk top in half the seeds, and a turned 0.25 x 0.30 m page could leave the region.
    s.cube("ViewingMat",[0,-.28,.78],[.45,.32,.04],"darkgreen")
    s.region("viewing",0,-.28,.43,.30,.80)
    s.cube("CameraFoot",[.25,.15,.785],[.18,.18,.05],"metal")
    s.cube("CameraPost",[.25,.15,1.095],[.035,.035,.57],"silver")
    s.cube("CameraArm",[.25,-.09,1.38],[.035,.48,.035],"silver")
    s.cube("CameraBracket",[.21,-.31,1.38],[.08,.035,.035],"silver")
    s.fixture("view_tilt","X",[0,-.31,1.38],[-60,15],15,
              geometry=[cube([0,0,-.11],[.12,.06,.20],"black"),
                        cylinder([0,0,-.22],.027,.02,"glass"),
                        {**cylinder([0,0,0],.012,.32,"silver","X"),"collision":False}])
    s.tray("page_source",-.55,-.25,.32,.38,.775,h=.03,color="wood")
    s.tray("specimen_source",.55,-.25,.30,.28,.775,h=.04,color="wood")
    s.obj("page",-.55,-.25,[.18,.24,.022],"box",z=.775,color="white",label="ABC")
    s.obj("specimen",.55,-.25,[.16,.12,.08],"box",z=.775,color="orange",role="three-dimensional specimen")
    fixture_settings(s,"A",view_tilt=0)
    fixture_settings(s,"B",view_tilt=-35)
    s.place("A","page","viewing",0,-.28);s.keep("A","specimen")
    s.place("B","specimen","viewing",0,-.28);s.keep("B","page")
    s.notes.append("Camera housing orientation and selected subject placement are the scored setup. "
                   "The housing is not a calibrated imaging sensor; field of view, focus and image legibility are not claimed. "
                   "The page is a rigid 0.18 x 0.24 m stack of pages, 2.2 cm thick.")
    result.append(s)

    s = spec(89, "presentation_kit_preparation", "Presentation Tool Kit", "Prepare my presentation kit.",
             ["Put the wireless slide remote and cue cards in the kit; leave the laser pointer and notebook in their source positions.",
              "Put the laser pointer and notebook in the kit; leave the slide remote and cue cards in their source positions."], "office")
    s.table("PresentationDesk", width=1.65, depth=.95)
    # Layout fix (2026-10-10): the kit sits at the front centre and every pick and place point is
    # within 0.20 m of a desk edge, so the robot reaches it standing upright (it had to reach 0.60 m
    # from behind the desk). User A's items lie left of the kit and user B's right of it, so no
    # carry passes over the items the user leaves in place.
    s.tray("kit",0,-.29,.56,.34,.78,h=.04,color="blue")
    s.obj("remote",-.68,-.30,[.055,.13,.022],"box",color="black",role="wireless slide remote",
          geometry=[cube([0,0,0],[.055,.13,.022],"black"),
                    cylinder([0,.025,.012],.009,.004,"teal"),
                    cylinder([0,-.015,.012],.009,.004,"white")])
    # A 2.2 cm stack of cue cards, as thick as the remote: the 1.2 cm stack could not be carried into
    # the kit in 5 of 7 physics episodes, while the remote and the notebook went in every time.
    s.obj("cue_cards",-.45,-.30,[.16,.105,.022],"box",color="white",label="ABC",role="cue cards")
    # A square-section pointer body: the former round one rolled off its upright pose when released.
    s.obj("laser_pointer",.45,-.30,[.15,.022,.022],"pointer",color="silver",role="laser pointer",
          geometry=[cube([0,0,0],[.15,.022,.022],"silver"),cube([.058,0,.010],[.022,.014,.004],"red")])
    s.obj("notebook",.68,-.28,[.20,.25,.025],"box",color="orange",label="NOTES",role="notebook")
    for p, selected, untouched in [("A",["remote","cue_cards"],["laser_pointer","notebook"]),
                                   ("B",["laser_pointer","notebook"],["remote","cue_cards"])]:
        s.place(p,selected[0],"kit",-.13,-.29)
        s.place(p,selected[1],"kit",.13,-.29)
        for name in untouched:s.keep(p,name)
    s.notes.append("The task scores selection and supported placement of actual tool-shaped rigid objects. "
                   "Buttons and pointer markings are visual identifiers; wireless control and laser emission are not simulated.")
    result.append(s)
    return result


def specifications():
    from scripts.expansion_industrial_catalog import specifications as industrial_specifications
    return home_office_specifications()+industrial_specifications()


if __name__ == "__main__":
    write_specs(specifications())
