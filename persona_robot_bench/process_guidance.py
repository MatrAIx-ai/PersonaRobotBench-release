"""Planner-visible control guidance from native task semantics and CPU probes.

This supplies action semantics and measurements, never scoring shortcuts or
generated evidence. A planner still chooses each action from observations.
"""


def planning_guidance(task, persona):
    key = task.key if hasattr(task, "key") else str(task)
    if key == "wrench_orientation":
        orientation = [0, 0, 0, 1] if persona == "A" else [1, 0, 0, 0]
        guidance = {
            "control": (
                "The whole wrench footprint must fit inside the pickup region; [0,-0.42,0.7725] is an interior target. "
                "Keep the exact persona heading with yaw_options_deg=[0]. Choose actions from current measured state and held hand; "
                "a sequence tested from the initial state does not establish feasibility for an existing left-hand grasp."
            ),
            "cpu_probe": {
                "seed": 100, "physics": False, "scope": "geometry_only",
                "native_success": True, "execution_faithful": persona == "A",
                "note": (
                    "A passed native checks and execution audit with zero arm/held-object furniture penetration. "
                    "B reached the native goal but failed the execution audit with 0.024803 m arm penetration during final settling. "
                    "Physical success has not been established by these CPU probes."
                ),
            },
        }
        if persona == "A":
            hint = {"position": [0, -0.42, 0.7725], "orientation_wxyz": orientation,
                    "yaw_free": False, "yaw_options_deg": [0]}
            guidance["tested_actions_from_initial_state"] = [
                {"skill": "pick", "object": "wrench", "side": "right", "speed_mps": 0.18, "place_hint": hint},
                {"skill": "place", "object": "wrench", "position": hint["position"],
                 "orientation_wxyz": orientation, "speed_mps": 0.15, "yaw_options_deg": [0]},
            ]
        return guidance
    if key == "table_clearing":
        return {
            "process": "Order is measured by when each object finally settles; later disturbance can change that time.",
            "groups": [["steak_knife", "glass"], ["plate", "fork"]] if persona == "A"
                      else [["plate"], ["steak_knife", "glass", "fork"]],
            "control": "Finish pick/place of every object in the first group before the next group. Keep placed objects clear of later paths.",
        }
    if key == "carrying_trips":
        return {
            "process": "Trips are robot-base crossings of x=0 toward +X while geometrically holding condiments.",
            "per_trip": 2 if persona == "A" else 1,
            "control": (
                "For A, pick one object in each explicit side before crossing x=0, place both before returning. "
                "For B, pick/place each object separately and leave the other hand empty. "
                "pick fixed_base=true keeps the current stance and solves with the waist locked when the other hand is full. "
                "pick grasp_kind='forward' requests a side grip; top grips on taller bottles can be over 0.16 m from the palm. "
                "pick carry_height_m is the requested world Z of the carried object's center; 1.11 m clears the 0.9 m counter for these objects. "
                "Use place_fixed_base after selecting a reachable table stance if automatic stance selection fails with both hands full. "
                "At x=1.1 the dining-table footprint needs base y<=-0.37; y=-0.4 is clear at standing pelvis 0.79. "
                "Check action results and robot.held before proceeding; do not cross the midline with an incomplete pair."
            ),
            "measurement": "Native holding requires each lifted object's center within 0.16 m of a distinct palm and its bottom >0.015 m above any support below it. Support heights are 0.9,0.758,0.75 m; environment attachment alone does not prove this.",
            "tested_first_pair": (
                "CPU capability probe: move_base to [-1.15,-0.45], yaw=1.57079632679, pelvis_z=0.79; "
                "pick pepper_mill side='right', grasp_kind='forward', fixed_base=true, carry_height_m=1.11; "
                "pick salt_shaker side='left', fixed_base=true, carry_height_m=1.11. "
                "Carry both to base [1.1,-0.4] at pelvis_z=0.79, then lower pelvis_z to0.65 at the same XY. "
                "place_fixed_base pepper_mill at [1.165,0.035,0.848], upright quaternion [1,0,0,0], then ordinary place salt_shaker at [1.035,0.035,0.803] with free yaw. "
                "This produced a counted two-hand crossing and correct placement of both objects; physical validation and the oil/soy pair remain necessary."
            ),
        }
    if key == "approach_side":
        return {
            "process": "A requires base within +/-60 degrees of user-facing +Y whenever within 1 m of user [0,0.2], and placement ahead of y=0.2. B requires base y<=0.2 throughout the episode.",
            "control": (
                "For A, route around the right at radius>=1 m before approaching from the front right. "
                "For B, pick water_bottle with side='right', then a geometry-tested stance is move_base x=0.64,y=-0.10,yaw=1.57079632679,pelvis_z=0.79. "
                "From there use place_fixed_base at [0.64,0.30,0.895] with upright quaternion [1,0,0,0] and yaw_options_deg in 15-degree increments from -180 to165. "
                "Ordinary place can automatically walk to a front stance and invalidate B; fixed-base placement cannot. "
                "This stance passed CPU geometry checks; physical success must still be measured."
            ),
        }
    if key == "cabinet_closing":
        return {
            "process": "Place cereal upright on shelf, then close cabinet_door to 0 rad. A peak speed <=0.5 rad/s in last 20 deg; B peak >=1.0 rad/s in last 10 deg.",
            "operate_options": {"speed": 0.28, "profile": "smoothstep"} if persona == "A"
                               else {"speed": 1.3, "profile": "linear"},
            "control": "operate speed is rad/s for this revolute door. Smoothstep is average speed and peaks near1.5x; linear maintains speed until closure. Regrasp strokes preserve profile. These profiles passed native checks under CPU geometry, but the default handle controller showed counter penetration and needs physical verification or an explicit reachable handle.",
        }
    return {}
