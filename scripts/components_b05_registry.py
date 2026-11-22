"""Explicit B05 implementation bindings; scoped authored fixtures, never implicit overrides.

The physics parameter tables retain Yi Ge's delivered B05 values. Existing pilot
clip registrations keep their original implementation unless b05 is requested.
"""
VERSION = 'b05_components_v1'

# Supported V2D ActionSense clips -> (task group, source sample_id). The group selects scene, fixture,
# drive/contact tuning, skills, checker and sim budget through GROUPS; the clip only names the source sample
# (motion_player/index.json row, cross-checked in build_scene) and its per-sample checker config.
FOOD_CLIPS = {
    103: ("peel_potato", "S00_split2_label016"),
    108: ("peel_potato", "S00_split2_label018"),
    113: ("peel_potato", "S00_split2_label020"),
    163: ("peel_potato", "S04_split1_label020"),
    101: ("peel_cucumber", "S00_split2_label002"),
    106: ("peel_cucumber", "S00_split2_label004"),
    111: ("peel_cucumber", "S00_split2_label006"),
    166: ("peel_cucumber", "S04_split1_label004"),
    191: ("peel_cucumber", "S05_split2_label006"),
    102: ("slice_cucumber", "S00_split2_label008"),
    107: ("slice_cucumber", "S00_split2_label010"),
    112: ("slice_cucumber", "S00_split2_label012"),
    127: ("slice_cucumber", "S02_split2_label012"),
    132: ("slice_cucumber", "S02_split2_label014"),
    162: ("slice_cucumber", "S04_split1_label010"),
    167: ("slice_cucumber", "S04_split1_label012"),
    172: ("slice_cucumber", "S04_split1_label014"),
    182: ("slice_cucumber", "S05_split2_label010"),
    187: ("slice_cucumber", "S05_split2_label012"),
    192: ("slice_cucumber", "S05_split2_label014"),
    109: ("slice_potato", "S00_split2_label024"),
    114: ("slice_potato", "S00_split2_label026"),
    124: ("slice_potato", "S02_split2_label028"),
    129: ("slice_potato", "S02_split2_label030"),
    134: ("slice_potato", "S02_split2_label032"),
    174: ("slice_potato", "S04_split1_label032"),
    184: ("slice_potato", "S05_split2_label028"),
    189: ("slice_potato", "S05_split2_label030"),
    105: ("slice_bread", "S00_split2_label030"),
    110: ("slice_bread", "S00_split2_label032"),
    115: ("slice_bread", "S00_split2_label034"),
    125: ("slice_bread", "S02_split2_label038"),
    185: ("slice_bread", "S05_split2_label038"),
    190: ("slice_bread", "S05_split2_label040"),
}
# Every group-specific constant. peel_potato / slice_cucumber rows are the frozen literals of the recorded
# controls and Astra episodes and must not move; the other rows are the batch-B plan's first guesses
# (deliverable/5_v2d/06_batch_B_plan_2026-10-22.md); a calibration run changes one number here.
# Code tests the family (group.startswith("peel_")) or reads this table; nothing tests clip numbers.
#  center_z    fixture/robot origin z: peel = clamp centre, slice = board frame (blade bottom .8255 at cut depth -.008)
#  drive       Cartesian axis stiffness N/m, damping N s/m, max force N (wrist fixed at 10000/400/200)
#  blade       wrist blade scale x,y,z m     contact  physxCollision:contactOffset m
#  peel_radius blade orbit radius = strip ring radius m     clamp_dy  clamp centre +Y offset from the core centre m
#  rail_dx     anti-roll rail centre offset from x=.7 m; None = no rails (bread blocks cannot roll)
#  extents     piece collider from initial.usda: ("cylinder", radius, half_thickness) with axis local Y, or ("box", [hx,hy,hz])
#  thickness   checker thickness per piece m (= collider height)     slot0/pitch  separate_slice slots y = slot0+index*pitch
#  order       preferred separation order (piece indices, outer slots first); with spread="topple" every target must be an end piece of the
#              remaining standing chain on its slot side when its turn comes (tests pin the landing-zone arithmetic for the shipped rows)
#  spread      separate_slice primitive: absent/"push" = frozen batch-A path (blade beside the piece, sweep at its bottom);
#              "topple" = upright target first tipped outward from its own top into measured free space, then pushed flat (separate_topple)
#  noun/pieces shared persona + skill-contract wording; peel rows keep the frozen slice clause ("cucumber", "twelve") verbatim
#  episode_s   sim budget s     max_decisions/max_requests  Astra protocol (components_food_run, prepare_component_astra)
#  eye         review camera offset from center (components_food_render)
#  strip_core_collision  peel: True = bonds keep strip/core contact on from the start, so a freed strip rests on the core instead of passing through it;
#              absent = the path recorded before this flag, strip/core pair filtered for the whole episode (a filtered pair stays out of contact after fracture)
#  core_radius peel with strip_core_collision: core collider radius m replacing the authored one, only when a bonded strip would otherwise overlap the core
#  clamp_size, clamp_dz  peel with strip_core_collision: clamp block size m and z offset from the core centre m, only when the default block (.06,.035,.16 at -.06) stands in the strips' way along the core
FOOD_GROUPS = {
    "peel_potato": dict(center_z=1.05, drive=(200000., 1800., 200.), blade=[.010, .004, .0015], contact=.0003, peel_radius=.0375, clamp_dy=.09,
                        order=[], noun="cucumber", pieces="twelve", episode_s=140, max_decisions=15, max_requests=20, eye=[-.40, -.50, .33], strip_core_collision=True),
    "peel_cucumber": dict(center_z=1.05, drive=(200000., 1800., 200.), blade=[.007, .004, .0015], contact=.0003, peel_radius=.0245, clamp_dy=.1375,  # blade, clamp_dy: first guess, calibrate
                          order=[], noun="cucumber", pieces="twelve", episode_s=140, max_decisions=15, max_requests=20, eye=[-.40, -.50, .33], strip_core_collision=True, core_radius=.0229, clamp_size=(.03, .035, .155), clamp_dz=-.0625),
    # core_radius: authored .0235 overlaps the bonded strip's inner face (.0245 - .00125 = .02325) by .25 mm and contact then breaks all 16 bonds during settling.
    # .0229 is the largest 0.1 mm step leaving the strip face more than the .3 mm contact offset clear; the potato's authored gap is already .53 mm.
    # clamp_size, clamp_dz: the default block is .06 wide with its top .02 above the axis, wider than this core, and strips 01 and 03 stopped against its front face with their centres at y +.03 and the
    # blade pinning them on the core (106 reference 3526528: 01 thrown at 9 m/s, FAIL_RUNAWAY_DYNAMICS). This block has the same bottom and depth, and its upper corners (+-.015, +.015) lie inside the core circle, so a strip on the core passes it.
    "slice_cucumber": dict(center_z=.851, drive=(20000., 250., 20.), blade=[.040, .004, .035], contact=.0001, rail_dx=.035, extents=("cylinder", .025, .00725), thickness=.0145,
                           slot0=-.34, pitch=.075, order=[0, 1, 2, 3, 4, 5, 11, 10, 9, 8, 7, 6], noun="cucumber", pieces="twelve", episode_s=240, max_decisions=32, max_requests=32, eye=[-.60, -.60, .45]),
    "slice_potato": dict(center_z=.851, drive=(20000., 250., 20.), blade=[.040, .004, .035], contact=.0001, rail_dx=.045, extents=("cylinder", .038, .00475), thickness=.0095,  # drive, rail_dx: first guess, calibrate
                         slot0=-.266, pitch=.096, order=[0, 7, 6, 5, 4, 1, 2, 3], spread="topple", noun="potato", pieces="eight", episode_s=180, max_decisions=32, max_requests=32, eye=[-.60, -.60, .45]),
    # r2 (109 reference/wrong-persona 2463588, 2474239): a 9.5 mm disc standing 76 mm tall tips at 7 deg; the push path's blade lands on the neighbour's
    # top, its 20 N friction drag topples the chain (both personas) and the piles never fully resolve. spread="topple" tips each chain end outward about
    # its outer bottom edge, so a disc lands with its centre 42.75 mm (t/2 + r) outside the chain face. Slots are symmetric about the chain centre .07:
    # slot_i = .07 + (i - 3.5) * .096; the landing centres of 03/04 (.022/.118) coincide with their slots, every other slide is outward, gaps 20 mm,
    # footprints -.304..0.444 on the -.38..0.52 board. Order: both chain ends alternately, 03 last and alone.
    "slice_bread": dict(center_z=.851, drive=(20000., 250., 20.), blade=[.040, .004, .035], contact=.0001, rail_dx=None, extents=("box", [.0475, .01475, .045]), thickness=.0295,  # drive, blade: first guess, calibrate
                        slot0=-.28, pitch=.14, order=[0, 1, 2, 5, 4, 3], spread="topple", noun="bread", pieces="six", episode_s=140, max_decisions=32, max_requests=32, eye=[-.60, -.60, .45]),
    # r2 (105 reference/wrong-persona 2463589, 2474240): the push path's blade lands on 01's top, drags 00+01 29 mm, both topple, the base kick throws
    # 02-05 58-110 mm and the top-riding blade flings 00 at 3 m/s (both personas). spread="topple" tips each chain end outward; a block lands with its
    # centre 59.75 mm (t/2 + hz) outside the chain face, 90 mm flat. Slots symmetric about .07: slot_i = .07 + (i - 2.5) * .14; the landings of 02/03
    # (-.005/.145) are within SLOT_TOL of their slots (0/.14), every other slide is outward, gaps 45-60 mm, footprints -.325..0.465 on the board.
}

MATERIAL_IDS = (117, 118, 148, 198)
POUR_IDS = (120, 159)

def routes():
    result = {}
    for number, (group, _) in FOOD_CLIPS.items():
        args = ['--clip', str(number)]
        if group.startswith('slice_'):
            args += ['--max-decisions', str(FOOD_GROUPS[group]['max_decisions'])]
        result[number] = ('components_food_b05.py', args, 'food_components',
                          'B05 authored Cartesian tool fixture; source motion and source persona unvalidated')
    for number in MATERIAL_IDS:
        result[number] = ('components_spread_clean_b05.py', ['--clip', str(number)],
                          'material_components', 'B05 explicit mounted-tool material variant')
    for number in POUR_IDS:
        result[number] = ('components_pour.py', ['--clip', str(number)], 'pour_components',
                          'B05 kinematically commanded source-locked jug; GPU PBD water; no grasp')
    return result
