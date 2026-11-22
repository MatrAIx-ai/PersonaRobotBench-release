"""How the current user is presented to the policy (the conditioning ladder).

  none        no user information: the persona-blind control
  id          an opaque user id only; a policy must learn the user from data
  structured  the task's preference fields plus process preferences (oracle)
  text        natural-language preference statements only
  profile     indirect facts about the user that imply the preference
  demos       final arrangements from this user's other episodes, no text

Reference goal poses are never included in any mode.
"""
import copy

MODES = ("none", "id", "structured", "text", "profile", "demos")


class ConditioningUnavailable(ValueError):
    pass


def available_modes(task):
    modes = ["none", "id", "structured", "text", "demos"]
    if task.spec.get("profile_text"):
        modes.insert(4, "profile")
    return modes


def condition(observation, task, persona, mode, demos=None):
    """Return a copy of a native observation with the persona replaced per `mode`."""
    if mode not in MODES:
        raise ValueError(f"Unknown conditioning mode {mode!r}; use one of {MODES}")
    obs = copy.deepcopy(observation)
    native = obs.pop("persona", None) or task.personas[persona]
    process = task.process_preferences(persona)
    obs["conditioning_mode"] = mode
    if mode == "none":
        obs["current_user"] = "unknown"
        return obs
    if mode == "id":
        obs["persona"] = {"user_id": f"{task.key}:{persona}"}
    elif mode == "structured":
        obs["persona"] = {"name": native.get("name"), "preferences": copy.deepcopy(native.get("preferences", {})),
                          "process_preferences": process.get("preferences", {}),
                          "text": _text(native, process)}
        for key in ("user_height_m",):
            if key in native:
                obs["persona"][key] = native[key]
    elif mode == "text":
        obs["persona"] = {"text": _text(native, process)}
    elif mode == "profile":
        profile = task.spec.get("profile_text", {}).get(persona)
        if not profile:
            raise ConditioningUnavailable(f"{task.key} has no profile text for persona {persona}")
        obs["persona"] = {"text": profile}
    elif mode == "demos":
        if not demos:
            raise ConditioningUnavailable("demos mode needs episodes of the same user from other seeds")
        obs["persona"] = {"demonstrations": [
            {"initial_objects": d["initial_state"], "final_objects": d["final_state"]} for d in demos]}
    return obs


def _text(native, process):
    parts = [native.get("preference_text", "").strip(), process.get("text", "").strip()]
    return " ".join(p for p in parts if p)
