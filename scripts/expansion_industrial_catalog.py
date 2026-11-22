"""Industrial endpoint task designs 30, 33, 34 and 104."""
import math

from scripts.expansion_task_support import ExpansionSpec, write_specs
from scripts.setup_task_generate import pose, quat


TASKS = [
    (104, "bench_vise_setup", "bench_vise_setup"),
    (33, "drill_press_setup", "drill_press_setup"),
    (34, "inspection_turntable_setup", "inspection_turntable_setup"),
    (30, "socket_set_preparation", "socket_set_preparation"),
]


def cube(position, size, color="metal", **extra):
    return dict(kind="cube", position=position, size=size, color=color, **extra)


def cylinder(position, radius, height, color="silver", axis="Z", **extra):
    return dict(kind="cylinder", position=position, radius=radius, height=height,
                color=color, axis=axis, **extra)


def ring(position, radius, height, thickness, color="silver", **extra):
    return dict(kind="ring", position=position, radius=radius, height=height,
                thickness=thickness, color=color, **extra)


def fixture_region(spec, name, fixture, x, y, width, depth, surface):
    spec.region(name, x, y, width, depth, surface)
    spec.cfg["regions"][name]["fixture_relative_to"] = fixture


def bench_vise():
    s = ExpansionSpec(104, "bench_vise_setup", "Personalized Bench Vise Setup",
                      "Set up the vise for this job.", [
        "For my narrow-stock job, put the blue narrow block upright on the vise bed between the jaws, set the jaw opening to 120 mm, and leave the orange wide block at its original position. Leave 10 mm clearance on each side of the selected stock; this is a loading setup, not a clamped workpiece.",
        "For my wide-stock job, put the orange wide block upright on the vise bed between the jaws, set the jaw opening to 260 mm, and leave the blue narrow block at its original position. Leave 10 mm clearance on each side of the selected stock; this is a loading setup, not a clamped workpiece.",
    ])
    s.table("ViseWorkbench", width=1.65, depth=1.20)
    s.cube("ViseBed", [-.105, .23, .845], [.50, .30, .07], "blue")
    s.cube("VisePedestal", [-.105, .23, .785], [.34, .24, .05], "metal")
    s.cube("FixedJaw", [-.235, .23, .94], [.05, .23, .12], "silver")
    s.cube("FixedJawFace", [-.208, .23, .94], [.004, .21, .10], "metal")
    # At displacement d, the moving jaw's inside face lies at -0.206+d.
    # The facing plate on the fixed jaw ends at -0.206: d is the clear gap.
    s.fixture("jaw_opening", "X", [-.181, .23, .94], [.10, .28], .19,
              "prismatic", assembly="Vise", friction=12, damping=8,
              geometry=[cube([0, 0, 0], [.05, .23, .12], "silver"),
                        cylinder([.15, 0, -.01], .014, .28, "metal", "X"),
                        cylinder([.28, 0, -.01], .011, .14, "silver"),
                        cylinder([.28, 0, .065], .017, .018, "black"),
                        cylinder([.28, 0, -.085], .017, .018, "black")])
    s.obj("narrow_stock", -.56, -.26, [.10, .13, .08], color="blue", mass=.35,
          label="NARROW", role="100 mm wide stock")
    s.obj("wide_stock", .46, -.25, [.24, .13, .08], color="orange", mass=.85,
          label="WIDE", role="240 mm wide stock")
    for persona, name, width, opening in (("A", "narrow_stock", .10, .12),
                                          ("B", "wide_stock", .24, .26)):
        x = -.206 + opening / 2
        region = "narrow_loading" if persona == "A" else "wide_loading"
        s.region(region, x, .23, width + .014, .15, .88)
        s.place(persona, name, region, x, .23)
        s.check(persona, "axis", "stock_long_axis_along_jaws", object=name,
                axis="Y", direction=[0, 1, 0], min_cos=math.cos(math.radians(5)))
        s.joint(persona, "jaw_opening", opening, .002)
        s.keep(persona, "wide_stock" if persona == "A" else "narrow_stock")
    s.notes.append("The vise has a fixed jaw, a moving jaw on a world-X prismatic joint, a solid supporting bed and a screw/handle silhouette. The 120/260 mm settings leave nominal 10 mm side gaps around 100/240 mm stock. Placement permits 7 mm lateral variation, jaw displacement 2 mm and yaw 5 degrees. Neither contact force nor clamping, machining or load restraint is asserted. Unselected stock must remain within the shared 8 mm / 2 degree unchanged tolerance.")
    return s


def drill_press():
    s = ExpansionSpec(33, "drill_press_setup", "Personalized Drill Press Setup",
                      "Prepare the drill press.", [
        "For my flat-stock job, place the blue 40 mm block flat at the centre of the drill table, raise the table to 1.01 m, and leave the orange tall block on the source counter. Keep the spindle off and leave clearance below its tip; do not drill.",
        "For my tall-stock job, stand the orange 190 mm block upright at the centre of the drill table, lower the table to 0.86 m, and leave the blue flat block on the source counter. Keep the spindle off and leave clearance below its tip; do not drill.",
    ])
    s.table("StockCounter", cx=.56, width=.76, depth=.95)
    s.cube("PressFoot", [-.45, .29, .065], [.72, .66, .13], "metal")
    # Layout fix (2026-10-13). The expert's handle for a vertical slide is the top face centre of
    # the sliding link's box; with the 0.56 x 0.50 m table plate and the collar on a column 0.39 m
    # behind the table centre, that point was 0.36 m behind the plate's front edge, and the torso
    # keeps 0.22 m from the plate, so the hand stopped 50 cm short (round 33, Astra). The plate is
    # now 0.34 x 0.30 m and the lift handle is a post 0.35 m right of the plate centre, on a rod
    # from the plate's right edge, carrying a bar 0.52 m further right at 0.24 m above the plate:
    # the link's box then spans the plate and the bar, so its top face centre, the handle, is the
    # post top, right of the drill head. With a lift bar at plate level the handle was 0.10 m right
    # of the plate centre, over the block's corner, and the hand coming down on it knocked the
    # block off its mark in 20 of 20 physics episodes (round 4); with the post 0.20 m right of the
    # plate centre the hand, moving to it at the height of its top, passed under the drill head and
    # the arm went 4 cm into the head (round 6, 8 of 10 planned A episodes), and with that post
    # 0.10 m lower the hand stopped 11-16 cm short of it (round 7, 20 of 20). The column stands
    # 0.30 m behind the table centre (0.20 m: the block carried to the table scraped it in 7 of 20).
    # The goal region keeps its original 0.30 x 0.30 m, and the head, quill and bit keep their
    # original heights, so either preset still puts the selected top 120 mm below the tip. Round 5
    # had shrunk the region to 0.30 x 0.24 m with a 0.26 m plate, raised the head 0.22 m so that the
    # tall block, set down before the table is lowered, cleared the bit, added a cabinet beside the
    # counter that kept the robot from picking the tall block with its left hand, and moved the
    # tall block to the counter's front edge to set its pick heading; round 6 undid all four, which
    # changed a check or steered the planner rather than fixing the task.
    s.cfg["furniture"].append(dict(name="PressColumn", **cylinder([-.45, .36, .81], .045, 1.36)))
    s.cube("PressHead", [-.45, .25, 1.47], [.25, .47, .20], "blue")
    s.cfg["furniture"].append(dict(name="Quill", **cylinder([-.45, .06, 1.30], .037, .18)))
    s.cfg["furniture"].append(dict(name="StationaryBit", **cylinder([-.45, .06, 1.195], .010, .03)))
    s.cfg["furniture"].append(dict(name="StationaryTip", kind="sphere", position=[-.45, .06, 1.176],
                                   size=[.016, .016, .012], color="silver"))
    s.cube("OffSwitch", [-.319, .11, 1.47], [.012, .07, .07], "red")
    # The hollow sliding collar clears the column by 10 mm, unlike a solid
    # collar block that would interpenetrate the stationary mast.
    # The box spans x -0.17..0.87 (plate to bar end) and y -0.15..0.375 (plate to collar), so its
    # top face centre is the post top at (0.35, 0.1125, 0.24).
    parts = [cube([0, 0, -.02], [.34, .30, .04], "silver"),
             cube([0, .18, -.045], [.12, .10, .05], "blue"),
             cube([.26, .1125, -.02], [.20, .03, .04], "blue"),
             cube([.35, .1125, .10], [.03, .03, .26], "blue"),
             cube([.61, .1125, .23], [.52, .02, .02], "blue")]
    for x in (-.065, .065):
        parts.append(cube([x, .30, -.04], [.02, .15, .12], "blue"))
    for y in (.235, .365):
        parts.append(cube([0, y, -.04], [.11, .02, .12], "blue"))
    s.fixture("table_height", "Z", [-.45, .06, .86], [0, .15], .075,
              "prismatic", assembly="DrillTable", geometry=parts,
              counterbalanced=True, friction=30, damping=12)
    fixture_region(s, "drill_table", "table_height", -.45, .06, .30, .30, .86)
    s.obj("flat_stock", .41, -.20, [.22, .17, .04], color="blue", mass=.35,
          label="FLAT", role="40 mm stock")
    s.obj("tall_stock", .73, .18, [.14, .14, .19], color="orange", mass=.75,
          label="TALL", role="190 mm stock")
    for persona, name, travel in (("A", "flat_stock", .15), ("B", "tall_stock", 0)):
        s.place(persona, name, "drill_table", -.45, .06)
        s.goals[persona][name]["position"][2] += travel
        s.joint(persona, "table_height", travel, .005)
        s.keep(persona, "tall_stock" if persona == "A" else "flat_stock")
    s.cfg["machine_state"] = {"spindle": "off", "actuation": "no spindle motor is modeled",
                                "tip_height_m": 1.17}
    s.notes.append("The press is a setup fixture with a permanently stationary spindle and no motor or drilling operation. The flat block is 40 mm high and the tall block 190 mm high; the 1.01/0.86 m table presets put either selected top at 1.05 m, 120 mm below the fixed tip. The movable support region follows measured table displacement. The open collar clears the fixed column. Idealized counterbalance suppresses table-link gravity; holding the added payload at a preset still requires physical validation. No clamp, holding force, drill contact or machining success is scored.")
    return s


def inspection_turntable():
    s = ExpansionSpec(34, "inspection_turntable_setup", "Personalized Inspection Turntable Setup",
                      "Present the part on the inspection turntable.", [
        "Place the sensor housing upright at the centre of the turntable, align it with the turntable index, and set the index to zero degrees so the blue front connector faces me. I inspect the connector face.",
        "Place the same sensor housing upright at the centre of the turntable, align it with the turntable index, and set the index to minus 90 degrees so the orange side fins face me. I inspect the side cooling feature.",
    ])
    # Layout fix (2026-10-13). The expert's handle for a turntable is the mean of its link box's
    # corners farthest from the axis, which for a plain disc is the axis itself, inside the
    # pedestal: no stance reached it (round 33, Astra). The turntable now carries an index knob,
    # 0.12 m across and reaching 0.105 m beyond the rim, 45 degrees clockwise of the blue mark, so
    # at the original start (45 degrees) it points along +X and user B's 135 degree turn carries it
    # through the front, within reach (pointing along -X it ended behind the table and B's turn
    # stopped 10 degrees short, round 7 CPU). The box is the link's axis-aligned
    # bound at the start angle, which turns the disc's own bounding square into a 0.62 m square at
    # 45 degrees, so the knob reaches 0.04 m past that square: the box corners farthest from the
    # axis are then the knob's and the handle lands on it (with a 0.065 m knob it lay on the axis,
    # round 5 CPU). The bench is 1.4 x 0.9 m with the 0.22 m turntable at its front
    # edge (centre 0.23 m in) and the housing on its right half, 0.14 m clear of the disc and
    # 0.03 m clear of the knob, so the platform centre is 0.45 m from a stance at the front edge
    # and the knob within reach of a stance at the front or a side edge at every heading (on the
    # 1.70 x 1.10 m bench the centre was 0.62 m from the nearest stance). With the housing 0.17 m
    # further left its body overlapped the knob at the start and was pushed off the bench as physics
    # separated them (round 6 physics, 7 of 10 A episodes). The start angle (45 degrees: A turns the table 45 degrees, B 135), the housing's
    # start orientation and the 0.32 m goal region are the original ones. Round 2 had started the
    # table at 90 degrees (B's turn 180 degrees), turned the housing 45 degrees at the start and cut
    # the region to 0.30 m; there A was 9/10 usable and B 0/10: B's set-down stance faced 30
    # degrees further left than its pick stance, so the wrist turned the housing 60 degrees and it
    # slipped 2-4 cm (10 of 10), and the hand leaving the peg after the first 160 degree stroke of
    # the half turn swept the housing 7 cm off centre (10 of 10). With the housing on the left half
    # (round 3) A's left-hand carries slipped 4-9 cm (A 2/10).
    s.table("InspectionBench", width=1.40, depth=.90)
    s.cfg["furniture"].append(dict(name="TurntablePedestal", **cylinder([0, -.22, .7875], .16, .055, "metal")))
    s.fixture("turntable_yaw", "Z", [0, -.22, .84], [-180, 180], 45,
              assembly="Turntable", friction=8, damping=5,
              geometry=[cylinder([0, 0, 0], .22, .05, "silver"),
                        cube([0, -.182, .0255], [.024, .045, .001], "blue", collision=False),
                        cube([.182, 0, .0255], [.045, .024, .001], "orange", collision=False),
                        cylinder([0.1874, -0.1874, .0325], .06, .065, "blue")])
    s.region("turntable_centre", 0, -.22, .32, .32, .865)
    geom = [cube([-.018, .005, 0], [.208, .17, .16], "grey"),
            cylinder([-.018, -.1025, 0], .028, .035, "blue", "Y"),
            cylinder([-.018, -.121, 0], .020, .002, "black", "Y", collision=False),
            cylinder([-.018, .005, .085], .023, .01, "yellow")]
    for y in (-.055, -.015, .025, .065):
        geom.append(cube([.104, y, 0], [.072, .016, .13], "orange"))
    for x in (-.080, .060):
        for y in (-.060, .065):
            geom.append(cube([x, y, -.085], [.025, .025, .01], "black"))
    s.obj("sensor_housing", .50, -.30, [.28, .25, .18], color="grey", mass=.65,
          geometry=geom, role="blue connector at local -Y; orange fins at local +X")
    for persona, degrees, axis in (("A", 0, "-Y"), ("B", -90, "X")):
        s.place(persona, "sensor_housing", "turntable_centre", 0, -.22, quat("Z", degrees))
        s.check(persona, "facing", "preferred_feature_faces_user", object="sensor_housing",
                axis=axis, direction=[0, -1], max_deg=6)
        s.joint(persona, "turntable_yaw", degrees, 3)
    s.notes.append("The dynamic housing has a blue cylindrical connector on local -Y, four orange fins on local +X, a top inspection button and four flat feet. Its footprint fits fully on the circular platform at both yaw targets. The index and housing orientations are both scored, but the housing is not welded to the platform: real transport depends on contact/friction and is unvalidated. Feature facing uses a six-degree angular threshold and turntable yaw a three-degree threshold. This endpoint task does not assert a completed inspection, image quality, defect detection or turntable-driven motion history.")
    return s


def socket_tools():
    s = ExpansionSpec(30, "socket_set_preparation", "Personalized Socket Set Preparation",
                      "Prepare the socket tools.", [
        "Put the blue-banded 12, 14 and 16 mm sockets upright in the pickup tray and lay the ratchet flat behind them. Leave the orange-banded 22, 24 and 26 mm sockets at their original positions; my small fasteners use the smaller set.",
        "Put the orange-banded 22, 24 and 26 mm sockets upright in the pickup tray and lay the ratchet flat behind them. Leave the blue-banded 12, 14 and 16 mm sockets at their original positions; my large fasteners use the larger set.",
    ])
    # Layout fix (2026-10-10): the tray sat at the back of the bench, its rows 0.55 m from the robot
    # and reached only from behind; held sockets and the ratchet were pushed into it (17/20 physics
    # episodes). Every pick already worked (80/80 in the physics check), so the sockets and the
    # ratchet keep their places; only the tray moves, to the front of a bench widened to 2.40 m,
    # right of the sockets, with its socket row 0.14 m and its ratchet row (still behind the sockets)
    # 0.25 m from the front edge, so every placement is upright from the front. The ratchet is the
    # first object, so the expert places it before the sockets and never carries it over them.
    s.table("SocketWorkbench", width=2.40, depth=1.02)
    s.tray("pickup_tray", .92, -.32, .52, .26, .772, .035, "teal")
    s.region("socket_row", .92, -.372, .46, .09, .772)
    s.region("ratchet_row", .92, -.2645, .40, .07, .772)
    ratchet_geometry = [cube([-.035, 0, -.003], [.27, .034, .018], "silver"),
                        cube([-.085, 0, 0], [.17, .045, .028], "black"),
                        cylinder([.127, 0, 0], .0325, .028, "silver"),
                        cube([.127, 0, .016], [.013, .013, .004], "silver")]
    s.obj("ratchet", 0, -.37, [.33, .065, .036], color="silver", mass=.34,
          geometry=ratchet_geometry, role="shared ratchet")
    # The grip's lower face is the support plane at -18 mm.
    ratchet_geometry[1]["position"][2] = -.004
    for index, nominal in enumerate((12, 14, 16, 22, 24, 26)):
        name = "socket_" + str(nominal)
        diameter = .025 + .0014 * nominal
        h = .058 if nominal < 20 else .074
        outer, inner = diameter / 2, nominal / 2000
        color = "blue" if nominal < 20 else "orange"
        # Hollow walls with a solid drive-end floor make an open cup-shaped
        # socket; circular bores approximate hexagonal manufacturing geometry.
        geometry = [ring([0, 0, 0], (outer + inner) / 2, h, outer - inner),
                    cylinder([0, 0, -h/2 + .004], outer, .008, "silver"),
                    ring([0, 0, -.010], outer - .0015, .010, .003, color, collision=False)]
        s.obj(name, -.55 + index*.22, -.13, [diameter, diameter, h], color="silver",
              mass=.065 + nominal*.0025, label=str(nominal), geometry=geometry,
              nominal_size_mm=nominal, socket_group="small" if nominal < 20 else "large")
    for persona, selected in (("A", (12, 14, 16)), ("B", (22, 24, 26))):
        for nominal in (12, 14, 16, 22, 24, 26):
            name = "socket_" + str(nominal)
            if nominal in selected:
                x = (.77, .92, 1.07)[selected.index(nominal)]
                s.place(persona, name, "socket_row", x, -.372)
            else:
                s.keep(persona, name)
        s.place(persona, "ratchet", "ratchet_row", .92, -.2645)
        s.check(persona, "axis", "ratchet_across_tray", object="ratchet",
                axis="X", direction=[1, 0, 0], min_cos=math.cos(math.radians(8)))
    s.notes.append("Both personas share one ratchet, one pickup tray and all six labelled sockets. Socket nominal bore diameters are 12/14/16/22/24/26 mm, with primitive circular openings standing in for hexagonal bores; no fastener fit or torque transfer is simulated. Coloured bands identify the two sets. Separate nonoverlapping tray regions put the upright selected sockets in front and the flat ratchet behind. Every unselected socket must retain its initial pose. Selecting a tool is an endpoint placement task, not evidence of insertion, fastening or torque control.")
    return s


def specifications():
    return [bench_vise(), drill_press(), inspection_turntable(), socket_tools()]


if __name__ == "__main__":
    write_specs(specifications())
