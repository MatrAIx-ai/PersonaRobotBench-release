"""Opt-in broker prompt projection and read-only, provenance-checked hints."""
import copy
import hashlib
import json
from pathlib import Path

QUARANTINED_COMMITS = {"7e7d66233e960a6384ec6c41fe1c07c38816f2d9"}
STANDARD_CHECKS = {"waist_tracked", "left_arm_tracked", "right_arm_tracked", "base_followed",
                   "held_objects_followed", "arm_clear_of_furniture", "held_object_clear_of_furniture"}
HINT_REVIEW_FILTER_REVISION = "review-exclusion/1"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compact_request(request):
    """Replace exact duplicate values with explicit references; never round numbers."""
    result = copy.deepcopy(request)
    result.pop("response_schema", None)
    aliases = {}

    def duplicate(container, key, value, source, target):
        if key in container and container[key] == value:
            container[key] = {"same_data_as": target}
            aliases[source] = target

    obs, state = result.get("observation", {}), result.get("measured_state", {})
    for key in ("objects", "time_s"):
        if key in state:
            duplicate(obs, key, state[key], "observation." + key, "measured_state." + key)
    robot = obs.get("robot", {})
    for key in ("held", "handles", "tcp"):
        if key in state:
            duplicate(robot, key, state[key], "observation.robot." + key, "measured_state." + key)
    names, values = robot.get("joint_names"), robot.get("joint_positions_rad")
    if (isinstance(names, list) and isinstance(values, list) and len(names) == len(values)
            and len(set(names)) == len(names) and dict(zip(names, values)) == state.get("joint_positions_rad")):
        robot["joint_positions_rad"] = {"same_joint_values_as": "measured_state.joint_positions_rad",
                                         "order": "observation.robot.joint_names"}
        aliases["observation.robot.joint_positions_rad"] = "measured_state.joint_positions_rad in observation.robot.joint_names order"
    history = result.get("skill_history", [])
    if history:
        duplicate(result, "last_skill_result", history[-1].get("result"), "last_skill_result",
                  "skill_history[-1].result")
    privileged = result.get("privileged_context", {})
    if "reference_state" in privileged:
        duplicate(privileged, "placement_targets", privileged["reference_state"],
                  "privileged_context.placement_targets", "privileged_context.reference_state")
    if "instruction" in result.get("task", {}):
        duplicate(obs, "instruction", result["task"]["instruction"], "observation.instruction", "task.instruction")
    return result, aliases


def v2_prompt(request, schema, instructions, hint=None):
    view, aliases = compact_request(request)
    stable_schema = copy.deepcopy(schema)
    stable_schema["properties"]["request_id"].pop("enum", None)
    stable = {key: view.pop(key) for key in ("task", "execution_contract", "planner_override") if key in view}
    dumps = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    prompt = (instructions + "\n\nBROKER POLICY v2: Use the exact request_id in DYNAMIC REQUEST. "
              "STATIC and DYNAMIC REQUEST together contain the request. same_data_as aliases point to "
              "unchanged values at the named request paths; same_joint_values_as preserves the listed joint order. "
              "No measured values or native goals were rounded or relaxed. Keep rationale concise. "
              "An observed recorded-prefix arm or held-object maximum furniture penetration above 0.02m "
              "is irreversible for that episode: later motion cannot erase a maximum. If this measured "
              "failure is present, return done and explain the failed attempt; it will still be saved/scored. "
              "Do not infer this from a failed skill alone. p95 tracking failures can sometimes recover; "
              "do not treat them, an unmet goal, or a hypothetical collision as irreversible. "
              "Any prior success hint is a historical example only: compare its initial conditions with "
              "fresh measured state and choose actions yourself; never blindly replay it.\n\n"
              "STABLE RESPONSE SCHEMA:\n" + dumps(stable_schema) + "\n\nSTATIC REQUEST:\n" + dumps(stable)
              + "\n\nDYNAMIC REQUEST:\n" + dumps(view))
    if hint is not None:
        prompt += "\n\nVERIFIED PRIOR SUCCESS HINT:\n" + dumps(hint)
    return prompt, aliases


def _json(path):
    return json.loads(Path(path).read_text())


def _episode_header(path):
    if path.suffix == ".npz":
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            return json.loads(str(data["__header__"]))
    import h5py
    with h5py.File(path) as data:
        return json.loads(data.attrs["header"])


def _synthetic(meta):
    return bool(meta.get("evaluation_fixture") or meta.get("synthetic_fixture")
                or meta.get("native_evidence", {}).get("synthetic_fixture"))


class ReviewExcluded(ValueError):
    """A rejection or invalid review sidecar excludes this candidate only."""
    def __init__(self, message, review):
        super().__init__(message)
        self.review = review


def _review_metadata(result_path):
    path = Path(result_path).with_name("review-exclusion.json")
    if not path.exists() and not path.is_symlink():
        return None
    review = {"path": str(path), "sha256": None}
    try:
        review["sha256"] = digest(path)
    except OSError as exc:
        review["read_error"] = f"{type(exc).__name__}: {exc}"
    return review


def _reject_reviewed_candidate(result_path, result, episode, task, persona):
    review = _review_metadata(result_path)
    if review is None:
        return
    try:
        raw = Path(review["path"]).read_bytes()
        review["sha256"] = hashlib.sha256(raw).hexdigest()
        sidecar = json.loads(raw)
        if not isinstance(sidecar, dict):
            raise ValueError("Expected a JSON object")
        if (sidecar.get("task") != task or sidecar.get("persona") != persona
                or type(sidecar.get("seed")) is not int
                or (sidecar["task"], sidecar["persona"], sidecar["seed"])
                != (result.get("task"), result.get("persona"), result.get("seed"))):
            raise ValueError("Review task/persona/seed does not match this result")
        if sidecar.get("decision") is not False:
            raise ValueError("Review exclusion must explicitly set decision=false")
        if not isinstance(sidecar.get("reason"), str) or not sidecar["reason"].strip():
            raise ValueError("Review exclusion requires a nonempty reason")
        if sidecar.get("result_sha256") != digest(result_path):
            raise ValueError("Review result hash mismatch")
        if episode is None or sidecar.get("episode_sha256") != digest(episode):
            raise ValueError("Review recording missing or episode hash mismatch")
    except Exception as exc:
        review.update(status="invalid", reason=f"{type(exc).__name__}: {exc}")
        raise ReviewExcluded("Invalid review exclusion; candidate withheld", review) from exc
    review.update(status="excluded", decision=False, reason=sidecar["reason"],
                  task=task, persona=persona, seed=sidecar["seed"])
    raise ReviewExcluded("Visually rejected candidate: " + sidecar["reason"], review)


def verified_hint(result_path, run_info_path, allowed_commits, task, persona, allowed_skills):
    """Read recorded success, raw actions and receipts; never grade a new attempt."""
    result_path = Path(result_path)
    result, run_info = _json(result_path), _json(run_info_path)
    episode = next((result_path.with_name("episode" + ext) for ext in (".npz", ".h5", ".hdf5")
                    if result_path.with_name("episode" + ext).exists()), None)
    _reject_reviewed_candidate(result_path, result, episode, task, persona)
    commits = {row.get("commit") for row in run_info}
    if (len(commits) != 1 or not commits <= set(allowed_commits) or commits & QUARANTINED_COMMITS
            or any(row.get("changed_files") != 0 for row in run_info)):
        raise ValueError("Untrusted, dirty or quarantined source commit")
    if (result.get("task") != task or result.get("persona") != persona or result.get("physics") is not True
            or result.get("scope") != "runtime" or _synthetic(result) or result.get("timeout")
            or result.get("outcome", {}).get("personalized_success") is not True
            or result.get("process", {}).get("validity") is not True
            or result.get("execution", {}).get("faithful") is not True):
        raise ValueError("Not a successful physical episode for this task/persona")
    checks = result["execution"].get("checks", {})
    if not STANDARD_CHECKS <= set(checks) or not all(value is True for value in checks.values()):
        raise ValueError("Missing or failed physical checks")
    if episode is None:
        raise ValueError("Missing raw recording")
    header = _episode_header(episode)
    meta = header["meta"]
    if (meta.get("task") != task or meta.get("persona") != persona or meta.get("seed") != result.get("seed")
            or meta.get("physics") is not True or meta.get("scope") != "runtime" or _synthetic(meta)):
        raise ValueError("Recording metadata contradicts the physical result")
    if (header.get("outcome", {}).get("outcome", {}).get("personalized_success") is not True
            or header.get("outcome", {}).get("execution", {}).get("faithful") is not True):
        raise ValueError("Raw recording does not contain the claimed success")
    controller = result.get("controller", {})
    if (controller.get("model") != "gpt-6-astra" or controller.get("reasoning_effort") != "ultra"
            or controller.get("error") or not controller.get("requests")):
        raise ValueError("Missing successful Astra Ultra controller provenance")
    if meta.get("controller", {}).get("attempt_id") != controller.get("attempt_id"):
        raise ValueError("Recording/controller attempt mismatch")
    receipts, authorized_actions = [], set()
    first_request = None
    for entry in controller["requests"]:
        response_path, receipt_path = Path(entry["response_file"]), Path(entry["receipt_file"])
        receipt, response, request = _json(receipt_path), _json(response_path), _json(entry["request_file"])
        identity = entry["request_id"]
        for evidence in (receipt, response):
            if (evidence.get("request_id") != identity or evidence.get("model") != "gpt-6-astra"
                    or evidence.get("reasoning_effort") != "ultra"):
                raise ValueError("Receipt/response provenance mismatch")
        command = receipt.get("command", [])
        if (receipt.get("status") != "inference_complete" or "-m" not in command
                or command[command.index("-m") + 1] != "gpt-6-astra"
                or 'model_reasoning_effort="ultra"' not in command
                or request.get("request_id") != identity or request.get("attempt_id") != controller.get("attempt_id")
                or request.get("task", {}).get("key") != task
                or request.get("observation", {}).get("current_user") != persona
                or receipt.get("response_sha256") != digest(response_path)
                or entry.get("response_sha256") != digest(response_path)):
            raise ValueError("Inference invocation/hash mismatch")
        authorized_actions.update(json.dumps({k: v for k, v in step["action"].items() if v is not None}, sort_keys=True)
                                  for step in response.get("steps", []))
        receipts.append({"path": str(receipt_path), "sha256": digest(receipt_path),
                         "request_id": identity, "response_sha256": digest(response_path)})
        first_request = first_request or request
    actions = [{"action": row["action"], "status": row.get("result", {}).get("status"),
                "reason": row.get("result", {}).get("reason"), "time_s": row.get("time")}
               for row in meta.get("skills", [])]
    if not actions or any(row["action"].get("skill") not in allowed_skills
                          or json.dumps(row["action"], sort_keys=True) not in authorized_actions for row in actions):
        raise ValueError("Recorded actions are missing or incompatible with the current interface")
    return {"task": task, "persona": persona, "seed": result["seed"],
            "initial_objects": meta.get("initial_state"),
            "initial_base_matrix": first_request.get("measured_state", {}).get("base_matrix"),
            "executed_actions": actions,
            "provenance": {"source_commit": next(iter(commits)), "result_path": str(result_path),
                           "result_sha256": digest(result_path), "episode_path": str(episode),
                           "episode_sha256": digest(episode), "receipts": receipts}}


def select_success_hint(roots, allowed_commits, task, persona, allowed_skills):
    rejected = []
    verification = {"review_filter_revision": HINT_REVIEW_FILTER_REVISION,
                    "visual_review_basis": "Known review exclusions are withheld. Other hints satisfy native physical/provenance checks only; no visual acceptance is implied."}
    for root in roots:
        folder = Path(root) / task
        for path in sorted(folder.glob(f"{task}-{persona}-*/result.json")):
            try:
                hint = verified_hint(path, folder / "run_info.json", allowed_commits, task, persona, allowed_skills)
                if len(json.dumps(hint, separators=(",", ":"))) > 12000:
                    raise ValueError("Hint exceeds the bounded context budget")
                return {"hint": hint, "rejected_candidates": rejected, **verification}
            except Exception as exc:
                row = {"path": str(path), "reason": f"{type(exc).__name__}: {exc}"}
                review = exc.review if isinstance(exc, ReviewExcluded) else _review_metadata(path)
                if review is not None:
                    row["review_exclusion"] = review
                rejected.append(row)
    return {"hint": None, "rejected_candidates": rejected, **verification}
