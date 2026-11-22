"""Scripted skill-track policies.

`expert` is a privileged demonstrator: it reads the persona's reference goal
(never shown to learning policies) and process preferences, and turns them
into pick/place skills with the persona's order, pace, approach, keep-outs and route.
A task's spec can also give per-persona carry turns (`expert.carry_yaw_deg`), with optional
`expert.carry_lift_m` (the turning height above the start and the goal), the hand that picks
an object (`expert.pick_side`; otherwise the stance search decides), objects carried in their
goal orientation (`expert.carry_goal_orientation`), the IK seeding of the final carry onto a
goal (`expert.place_ik_seed`), users whose episodes start from no remembered stances or IK
seeds (`expert.fresh_controller_state`), objects that go to the other hand, turned over, before
they are placed (`expert.handover`), fixtures to set right after an object is placed instead
of at the end (`expert.operate_after`), a task-level `expert.pick_retry` that retries a dislodged
pick once from where the object sits while keeping its place queued, and a task-level
`expert.clear_placed_objects` that makes every carry clear not only furniture but objects already
set down, and per-persona `expert.loading_order` for objects without a process order;
all off unless the spec names them.
`blind_expert` executes one fixed persona's plan for every user, the
persona-blind control. `noop` ends immediately.
"""
import math

import numpy as np

PACE_SPEED_MPS = {"careful": 0.16, "brisk": 0.50}
DEFAULT_SPEED_MPS = 0.30


class SkillExpert:
    privileged = True

    def __init__(self, task, persona, plan_as=None):
        self.task, self.persona = task, persona
        self.plan_persona = plan_as or persona
        self.queue = None
        self.last, self.put_back, self.picked_from = None, None, {}
        self.issued, self.retried = {}, set()

    def reset(self):
        self.queue = None
        self.last, self.put_back, self.picked_from = None, None, {}
        self.issued, self.retried = {}, set()

    def __call__(self, observation):
        if self.queue is None:
            self.queue = self.plan(observation)
        held = set(observation.get("robot", {}).get("held", {}).values())
        last, self.last = self.last, None
        if last and last["skill"] == "place" and last["object"] in held and last is not self.put_back:
            # Placing failed with the object in hand: set it down where it was picked up (reachable
            # moments ago), so the hand is free for the rest of the plan.
            start = self.picked_from[last["object"]]
            self.last = self.put_back = {
                "skill": "place", "object": last["object"], "position": start["position"],
                "orientation_wxyz": start["orientation_wxyz"], "keep_level": True,
                "yaw_options_deg": list(range(-180, 180, 15)),
                **({"speed_mps": last["speed_mps"]} if "speed_mps" in last else {})}
            if last.get("clears_objects"):
                self.put_back["clears_objects"] = True
            if last.get("handover"):  # it may be upside down in the other hand: set it down as held
                self.put_back.update(orientation_wxyz=list(observation["objects"][last["object"]]["orientation_wxyz"]),
                                     keep_level=False)
            return self.last
        retry_picks = bool(self.task.spec.get("expert", {}).get("pick_retry"))
        while self.queue and self.queue[0]["skill"] == "place" and self.queue[0]["object"] not in held:
            place = self.queue.pop(0)  # its pick failed; move on unless retrying once
            name = place["object"]
            if retry_picks and name in self.issued and name not in self.retried:
                self.retried.add(name)
                self.queue.insert(0, dict(self.issued[name]))
                self.queue.insert(1, place)
                break
        action = self.queue.pop(0) if self.queue else {"skill": "done"}
        if action["skill"] == "pick":
            if retry_picks:
                self.issued[action["object"]] = dict(action)
            pose = observation["objects"][action["object"]]
            self.picked_from[action["object"]] = {"position": list(pose["position"]),
                                                  "orientation_wxyz": list(pose["orientation_wxyz"])}
        self.last = action
        return action

    def plan(self, observation):
        task, persona = self.task, self.plan_persona
        if hasattr(task.native, "expert_plan"):  # a package adapter's native contact skills
            return task.native.expert_plan(persona)
        prefs = task.process_preferences(persona).get("preferences", {})
        speed = PACE_SPEED_MPS.get(prefs.get("pace"), DEFAULT_SPEED_MPS)
        goal = task.reference_state(persona)
        if task.config.get("task_type") == "lift_table":
            height = task.personas[persona]["preferences"]["table_surface_height_m"]
            return [{"skill": "set_table_height", "height_m": height}]
        movers = task.goal_movers(persona)
        expert = task.spec.get("expert", {})
        turns = expert.get("carry_yaw_deg", {}).get(persona, {})
        hands = expert.get("pick_side", {}).get(persona, {})
        laid = set(expert.get("carry_goal_orientation", {}).get(persona, []))  # carried as set down (laid flat)
        place_seeds = expert.get("place_ik_seed", {}).get(persona, {})
        handovers = expert.get("handover", {}).get(persona, {})
        if isinstance(handovers, list):
            handovers = {n: True for n in handovers}
        operate_after = expert.get("operate_after", {}).get(persona, {})
        operated = []
        order = [n for group in prefs.get("object_order", []) for n in group if n in movers]
        order += [n for n in expert.get("loading_order", {}).get(persona, []) if n in movers and n not in order]
        order += [n for n in movers if n not in order]
        current = observation["objects"]
        actions = []
        for name in order:
            target = task.placement_target(goal, name, {f: current[f]["joint_position"] for f in task.fixture_names})
            fold = _fold_action(task, name, current[name], target)
            if fold:
                actions.append(fold)
            allowed = task.yaw_options(persona, name)
            yaws = _interior(allowed)
            # The grasp is chosen so the object can be set down there; aligning the hand with the
            # goal heading matters only when the heading is constrained.
            hint = {"position": target["position"], "orientation_wxyz": target["orientation_wxyz"],
                    "yaw_free": len(yaws) >= 24, "yaw_options_deg": yaws}
            pick = {"skill": "pick", "object": name, "speed_mps": speed, "place_hint": hint}
            if name in hands:  # the named hand picks it (otherwise the stance search chooses)
                pick["side"] = hands[name]
            turned = turns.get(name)
            if turned:  # a top-down grasp turns about the vertical with the forearm; one stance for both ends
                pick.update(grasp_kind="top_down", fixed_base=True)
                setting = task.spec.get("carry_turn", {})  # opt-in settings of the turn (skills._turn_setting)
                if setting.get("shape_steps"):
                    pick["shape_steps"] = setting["shape_steps"]
                if setting.get("pick_speed_mps"):
                    pick["speed_mps"] = min(speed, setting["pick_speed_mps"])
                lift = expert.get("carry_lift_m", {}).get(persona, {}).get(name)
                if lift is not None:  # how high above its start and its goal the object is turned
                    pick["lift_m"] = lift
            if name in laid:  # turned to its goal orientation right after the pick, and carried that way
                pick["carry_orientation_wxyz"] = list(target["orientation_wxyz"])
            actions.append(pick)
            place = {"skill": "place", "object": name, "position": target["position"],
                     "orientation_wxyz": target["orientation_wxyz"], "speed_mps": speed,
                     "approach": prefs.get("approach", {}).get(name, "from_above"), "keep_level": True,
                     "yaw_options_deg": yaws, "yaw_fallback_deg": [d for d in allowed if d not in yaws]}
            if turned:
                place["carry_yaw_deg"] = turned
                if lift is not None:
                    place["lift_m"] = lift
            if name in laid:  # set down as carried; held at one end, it can need the torso turned far
                place.update(keep_level=False, careful_folds=True)
            if name in place_seeds:
                place["ik_seed"] = place_seeds[name]
            if handovers.get(name):  # the other hand takes it turned over, then sets it down as held
                place.update(handover=handovers[name], keep_level=False)
            if name in prefs.get("near_target_max_speed_mps", {}):
                place["near_target"] = prefs["near_target_max_speed_mps"][name]
            if expert.get("clear_placed_objects"):
                place["clears_objects"] = True
            via = route_via(task, persona, name, current[name]["position"], target["position"]) or _keep_out_via(
                task, current, name, current[name]["position"], target["position"],
                prefs.get("carry_keep_out", {}).get(name, []))
            if via:
                place["via"] = via
            actions.append(place)
            for fixture in operate_after.get(name, []):  # e.g. close the drawer it went into at once
                if fixture in task.goal_fixtures(persona) and fixture not in operated:
                    actions.append({"skill": "operate", "fixture": fixture, "value": goal[fixture]["joint_position"]})
                    operated.append(fixture)
        # Close or set doors, drawers, knobs and lids once everything is inside.
        for name in task.goal_fixtures(persona):
            if name not in operated:
                actions.append({"skill": "operate", "fixture": name, "value": goal[name]["joint_position"]})
        return actions


def _interior(offsets, step=15, margins=(30, 15)):
    """Headings with acceptable neighbours on both sides, so small errors stay acceptable: 30 deg
    of margin where the goal leaves room (a mug can turn 10 deg as it settles), else 15."""
    allowed = set(offsets)
    for margin in margins:
        inner = [d for d in offsets
                 if all(((d + s + 180) % 360 - 180) in allowed for k in range(1, margin // step + 1) for s in (-k * step, k * step))]
        if inner:
            return inner
    return list(offsets)


def _fold_action(task, name, now, target):
    """Laundry: fold or unfold a garment before moving it, as its goal requires."""
    joints = task.config["objects"][name].get("fold_joints")
    if not joints:
        return None
    wanted = target.get("fold_angles_rad", {})
    folded = any(abs(a) > 1.0 for a in wanted.values())
    is_folded = any(abs(a) > 1.0 for a in now.get("fold_angles_rad", {}).values())
    if folded != is_folded:
        return {"skill": "fold" if folded else "unfold", "object": name}
    return None


def _keep_out_via(task, state, name, start, goal, blockers, margin=0.05):
    """Waypoints that route a carried object in front of keep-out objects."""
    boxes = []
    for blocker in blockers:
        cfg = task.config["objects"][blocker]
        center, half = np.asarray(state[blocker]["position"], float), np.asarray(cfg["size"], float) / 2
        boxes.append((center[:2] - half[:2] - margin, center[:2] + half[:2] + margin))
    if not boxes:
        return None
    a, b = np.asarray(start[:2], float), np.asarray(goal[:2], float)
    hits = any(any(np.all(p >= lo) and np.all(p <= hi) for lo, hi in boxes)
               for p in (a + (b - a) * s for s in np.linspace(0, 1, 50)))
    if not hits:
        return None
    y_front = min(lo[1] for lo, _ in boxes) - 0.06
    return [[float(a[0]), y_front, 0.0], [float(b[0]), y_front, 0.0]]


def route_via(task, persona, name, start, goal, side_margin=0.07):
    """Tabletop transfer: waypoints that carry the object past the obstacle on the side the
    user names (their left is -X), sideways along the start and goal rows and clear of the
    obstacle by `side_margin` beyond the object's half-diagonal. None for every other task,
    or when the obstacle is not between the two rows."""
    if task.config.get("task_type") != "tabletop_transfer":
        return None
    obstacle = task.config.get("obstacle")
    route = task.personas[persona]["preferences"].get("route")
    if not obstacle or route not in ("left", "right"):
        return None
    (cx, cy, _), (sx, _, _) = obstacle["center"], obstacle["size"]
    if not min(start[1], goal[1]) < cy < max(start[1], goal[1]):
        return None
    size = task.config["objects"][name]["size"]
    x = cx + (sx / 2 + math.hypot(size[0], size[1]) / 2 + side_margin) * (-1.0 if route == "left" else 1.0)
    return [[float(x), float(start[1]), 0.0], [float(x), float(goal[1]), 0.0]]


class NoOp:
    privileged = False

    def __init__(self, task, persona):
        pass

    def reset(self):
        pass

    def __call__(self, observation):
        return {"skill": "done"}


POLICIES = {
    "expert": lambda task, persona: SkillExpert(task, persona),
    "blind_expert": lambda task, persona: SkillExpert(task, persona, plan_as=task.persona_ids()[0]),
    "noop": NoOp,
}


def make_policy(name, task, persona):
    if name not in POLICIES:
        raise KeyError(f"Unknown policy {name!r}; available: {sorted(POLICIES)}")
    return POLICIES[name](task, persona)


def run_episode(env, policy, persona, seed, conditioning="structured", split=None, policy_name="expert",
                max_actions=64):
    """Roll out one skill-track episode and return the scored Episode."""
    observation = env.reset(persona, seed=seed, conditioning=conditioning, split=split, policy=policy_name)
    if persona in getattr(env.task, "spec", {}).get("expert", {}).get("fresh_controller_state", ()):
        from .control.skills import forget_state
        forget_state(env)
    policy.reset()
    for _ in range(max_actions):
        observation, done, info = env.step(policy(observation))
        if done:
            break
    episode = env.finish()
    episode.meta["privileged_policy"] = bool(getattr(policy, "privileged", False))
    episode.outcome["privileged_policy"] = episode.meta["privileged_policy"]
    return episode
