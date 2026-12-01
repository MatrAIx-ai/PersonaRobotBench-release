"""Deterministic persona-decision comparison across bench models (CPU only).

This exercises the prompt, selection and scoring layers of PersonaRobotBench:
each task/persona case becomes one fixed prompt, the model commits to the
discrete decisions the persona encodes, and a deterministic matcher scores them
against the authored case record. It is not an embodiment run -- no Isaac Sim,
no robot execution -- and results are labelled accordingly.

Same seed + same inputs produce the same prompt bytes (``prompt_sha256``) and
the same score. Model text itself is not deterministic; that is the one
non-determinism this module cannot remove, and it is recorded per call.
"""

from __future__ import annotations

import hashlib
import json
import re

from .catalog import case_preferences, load_task


SYSTEM_PROMPT = (
    "You are the decision layer of PersonaRobotBench, a benchmark for whether a robot "
    "respects the current user's preferences. You receive a shared task instruction, the "
    "user's stated preferences and the scene's object ids. Commit to the discrete decisions "
    "a robot would execute. Reply with one JSON object and nothing else: "
    '{"decisions": {"<key>": <value>, ...}, "plan": "<one sentence>"}. '
    "Use exactly the requested decision keys. Values must be concrete (an object id, a side, "
    "a speed, or a list of object ids); no hedging or alternatives."
)

_DEFAULT_TOKENS = 700
DEFAULT_TASKS = (1, 2, 9, 11, 18, 100)
DEFAULT_PERSONAS = ("A", "B")


class DecisionError(ValueError):
    """A model reply violates the decision contract."""


def load_cases(tasks=DEFAULT_TASKS, personas=DEFAULT_PERSONAS, *, repo_root=None):
    """Build the deterministic case matrix (one entry per task x persona)."""
    cases = []
    for number in tasks:
        spec = load_task(number, repo_root=repo_root) if repo_root else load_task(number)
        objects = _object_ids(spec)
        for persona in personas:
            if persona not in spec.cases:
                raise DecisionError(f"Task {spec.id} has cases {', '.join(spec.cases)}, not {persona!r}")
            record = spec.cases[persona]
            preferences = case_preferences(record)
            if not isinstance(preferences, dict) or not preferences:
                raise DecisionError(f"Task {spec.id} case {persona} has no scorcable preferences")
            messages = build_messages(spec, persona, record, preferences, objects)
            cases.append({
                "case_id": f"task-{spec.id}/{persona}",
                "task_id": spec.id,
                "folder": spec.folder,
                "persona": persona,
                "preference_text": record.get("preference_text", ""),
                "expected": preferences,
                "object_ids": objects,
                "messages": messages,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            })
    return cases


def _object_ids(spec):
    config_path = None
    try:
        from .catalog import REPO_ROOT
        config_path = REPO_ROOT / "tasks" / spec.folder / "config" / "task.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    objects = config.get("objects")
    if isinstance(objects, dict):
        return sorted(objects)
    return []


def build_messages(spec, persona, record, preferences, objects):
    """Fixed bytes for a fixed case: no timestamps, no sampling hints."""
    payload = {
        "task_id": spec.id,
        "task": spec.folder,
        "shared_instruction": spec.instruction,
        "persona_case": persona,
        "persona_preference_text": record.get("preference_text", ""),
        "scene_object_ids": objects,
        "decision_keys": sorted(preferences),
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                               indent=2, allow_nan=False)},
    ]


def extract_json(text):
    """First JSON object in the reply, tolerating a ```json fence."""
    if not isinstance(text, str) or not text.strip():
        raise DecisionError("empty model reply")
    body = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL)
    if fence:
        body = fence.group(1).strip()
    start, end = body.find("{"), body.rfind("}")
    if start == -1 or end <= start:
        raise DecisionError("model reply carries no JSON object")
    try:
        parsed = json.loads(body[start:end + 1])
    except json.JSONDecodeError as exc:
        raise DecisionError("model reply JSON is invalid") from exc
    if not isinstance(parsed, dict):
        raise DecisionError("model decisions must be a JSON object")
    decisions = parsed.get("decisions", parsed)
    if not isinstance(decisions, dict):
        raise DecisionError("model decisions must be a JSON object")
    return decisions


def normalize(value):
    if isinstance(value, (list, tuple)):
        return sorted(_tokens(" ".join(str(item) for item in value)))
    return _tokens(str(value))


def _tokens(text):
    text = re.sub(r"[^0-9a-z]+", " ", text.lower())
    return [token for token in text.split() if token]


def _literal_match(expected, actual):
    """Scoring v1: every token of the authored value appears in the answer.

    Kept frozen as the baseline every alias rule is checked against: an exact
    token answer must never score lower than it did before an alias existed.
    """
    if actual is None:
        return False
    wanted = normalize(expected)
    got = normalize(actual)
    if not wanted:
        return False
    return all(token in got for token in wanted)


#: Scoring contract version. Bumped whenever the matcher's verdicts can change;
#: every comparison record carries it.
SCORING_VERSION = "2.0.0"

#: Version of ``EQUIVALENCE_ALIASES`` alone.
EQUIVALENCE_VERSION = 2

#: Field-scoped equivalences. Only an (authored field, authored value) pair
#: listed here may accept a phrasing v1 rejected, and only that field may do it,
#: so a left/right answer can never be accepted by an alias written for a
#: placement field.
#:
#: Every entry is traceable to the task's own authored record -- never invented
#: to make a model pass:
#:
#: * ``mug_placement / away_from_electronics`` -- ``tasks/shared_desk/config/
#:   benchmark.json`` process persona A: ``carry_keep_out {"mug": ["keyboard",
#:   "monitor"]}``, text "never carry the mug over the keyboard or monitor", and
#:   the reference goal places the mug at x = -0.50 (left edge, apart from the
#:   mouse/keyboard cluster). "Away from electronics" therefore means away from
#:   the keyboard/monitor cluster; the aliases say exactly that.
#: * ``mug_placement / upper_right_corner`` -- same file: the reference goal for
#:   persona B places the mug at x = +0.46, y = +0.27, i.e. the upper-right
#:   region of the desk, and the check tag is ``^mug_upper_right$``. "Top right"
#:   is the same region in ordinary English.
#: * ``screen_faces`` and ``tilt`` -- ``tasks/monitor_adjustment/config/
#:   personas.json`` (Task 100). The authored texts are "toward my seated
#:   position", "toward the collaborator on my right", "slight upward tilt" and
#:   "tilt it farther upward"; the alias accepts the same decision said with a
#:   different word ("seated user", "right", "slightly upward"). "upward" alone
#:   is deliberately absent from ``farther upward``: it does not distinguish
#:   persona C's steeper tilt (success range -25..-19 degrees) from A/B's
#:   slight one (-8..-2 degrees).
#:
#: A field absent here stays strictly literal (sides, storage targets,
#: beverages, utensil lists, handle orientation).
EQUIVALENCE_ALIASES = {
    "mug_placement": {
        "away_from_electronics": (
            "far from keyboard and monitor",   # observed: zai/glm-5.3-flash, task-1/A
            "far from the keyboard and monitor",
            "away from keyboard and monitor",
            "away from the keyboard and monitor",
            "clear of keyboard and monitor",
            "clear of the keyboard and monitor",
        ),
        "upper_right_corner": (
            "top right corner",
            "top right",
            "upper right",
        ),
    },
    "screen_faces": {
        "seated position": (
            "seated user",          # observed: gpt-6.2-astra, task-100/A
            "seated person",
            "user",                 # observed: claude-opus-5-5, task-100/A
        ),
        "collaborator on the right": (
            "right",                # observed: gpt-6.2-astra and claude-opus-5-5, task-100/B
            "to the right",
            "right side",
        ),
    },
    "tilt": {
        "slight upward": (
            "slightly upward",      # observed: gpt-6.2-astra, task-100/A
            "slight up",            # observed: claude-opus-5-5, task-100/B
            "slightly up",
        ),
    },
}


def equivalence_aliases(field, expected):
    """Alias phrasings authored for one field value; empty when none apply."""
    if not isinstance(field, str) or isinstance(expected, (list, tuple, dict)):
        return ()
    return EQUIVALENCE_ALIASES.get(field, {}).get(str(expected), ())


def match_rule(field, expected, actual):
    """Name the rule that accepts ``actual``, or ``""`` when nothing does.

    ``literal`` is the v1 token-subset rule; ``equivalence:<field>=<value>`` is a
    documented alias. The name of the rule travels into every result record so a
    verdict can be explained without re-deriving it.
    """
    if _literal_match(expected, actual):
        return "literal"
    for alias in equivalence_aliases(field, expected):
        if _literal_match(alias, actual):
            return f"equivalence:{field}={expected}"
    return ""


def field_matches(expected, actual, *, field=None):
    """Score one field: v1 literal tokens first, then a documented alias.

    Deterministic and deliberately tight: ``right_sofa`` matches
    ``"the sofa on the right"`` but not ``"sofa"``. ``field`` must be the
    authored decision key for an alias to apply; without it the matcher is
    exactly scoring v1. Inspect raw replies when a near miss matters.
    """
    return bool(match_rule(field, expected, actual))


def score_case(expected, decisions):
    rules = {key: match_rule(key, value, decisions.get(key))
             for key, value in expected.items()}
    fields = {key: bool(rule) for key, rule in rules.items()}
    matched = sum(1 for ok in fields.values() if ok)
    total = len(fields)
    if matched == total:
        outcome = "PASS"
    elif matched:
        outcome = "PARTIAL"
    else:
        outcome = "FAIL"
    return {"fields": fields, "rules": rules, "matched": matched, "total": total,
            "outcome": outcome}


def evaluate_reply(case, text):
    try:
        decisions = extract_json(text)
    except DecisionError as exc:
        return {"outcome": "ERROR", "matched": 0, "total": len(case["expected"]),
                "fields": {}, "decisions": {}, "error": str(exc)}
    scored = score_case(case["expected"], decisions)
    scored["decisions"] = decisions
    scored["error"] = ""
    return scored


def run_case(client, case, model, *, parse_retries=1):
    """One scored call. Returns a record suitable for JSONL and the table.

    A reply that is not parseable gets ``parse_retries`` further calls with the
    same bytes (the prompt is unchanged, so determinism is unaffected); the
    number of retries is recorded.
    """
    result = client.chat(model, case["messages"], max_tokens=_DEFAULT_TOKENS)
    scored = evaluate_reply(case, result.text)
    retries = 0
    while scored["outcome"] == "ERROR" and retries < parse_retries:
        retries += 1
        result = client.chat(model, case["messages"], max_tokens=_DEFAULT_TOKENS)
        scored = evaluate_reply(case, result.text)
    return {
        "model": model,
        "served_model": result.served_model,
        "candidate": result.candidate,
        "case_id": case["case_id"],
        "task_id": case["task_id"],
        "folder": case["folder"],
        "persona": case["persona"],
        "outcome": scored["outcome"],
        "matched": scored["matched"],
        "total": scored["total"],
        "fields": scored["fields"],
        "rules": scored.get("rules", {}),
        "scoring_version": SCORING_VERSION,
        "error": scored["error"],
        "latency_s": round(result.latency_s, 3),
        "prompt_tokens": result.usage.get("prompt_tokens"),
        "completion_tokens": result.usage.get("completion_tokens"),
        "cost_usd": None,
        "prompt_sha256": case["prompt_sha256"],
        "request_sha256": result.request_sha256,
        "finish_reason": result.finish_reason,
        "parse_retries": retries,
        "attempts": list(result.attempts),
        "expected": case["expected"],
        "decisions": scored.get("decisions", {}),
        "reply": result.text,
    }


def failure_record(case, model, error):
    return {
        "model": model, "served_model": "", "candidate": "", "case_id": case["case_id"],
        "task_id": case["task_id"], "persona": case["persona"], "outcome": "UNAVAILABLE",
        "matched": 0, "total": len(case["expected"]), "fields": {}, "rules": {},
        "scoring_version": SCORING_VERSION, "error": str(error),
        "latency_s": None, "prompt_tokens": None, "completion_tokens": None, "cost_usd": None,
        "prompt_sha256": case["prompt_sha256"], "request_sha256": "", "finish_reason": "",
        "parse_retries": 0, "attempts": [],
        "expected": case["expected"], "decisions": {}, "reply": "",
    }


def markdown_table(records):
    header = ("| model | task | persona | outcome | fields | latency s | tokens in/out | cost |\n"
              "|---|---|---|---|---|---|---|---|\n")
    lines = []
    for row in records:
        tokens = "-"
        if row["prompt_tokens"] is not None or row["completion_tokens"] is not None:
            tokens = f"{row['prompt_tokens'] or 0}/{row['completion_tokens'] or 0}"
        latency = "-" if row["latency_s"] is None else f"{row['latency_s']:.2f}"
        cost = "-" if row["cost_usd"] is None else f"${row['cost_usd']:.4f}"
        task = f"{row['task_id']} {row.get('folder', '')}".strip()
        lines.append(f"| {row['model']} | {task} | {row['persona']} | "
                     f"{row['outcome']} | {row['matched']}/{row['total']} | {latency} | "
                     f"{tokens} | {cost} |")
    return header + "\n".join(lines) + "\n"
