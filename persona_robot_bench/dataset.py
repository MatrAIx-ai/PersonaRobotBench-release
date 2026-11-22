"""Package rollouts into a release: one LeRobot dataset per task, a manifest and a card.

    python -m persona_robot_bench dataset runs/isaac --out datasets/prb-v0 [--require-physics] [--split train] [--paired]

An episode is included when its result says the user's goal was met, the
process validity checks passed and, for physics runs, the execution was
faithful (joints tracked, base and held objects followed). With `--split`,
only episodes whose seed belongs to that split are kept. Held-out test
layouts are never released: a build that finds one among its inputs stops.

Failed and unfaithful episodes are not thrown away but never mixed in: they go
to a separate flagged set, `flagged/<task>`, in the same format, with their
exclusion reasons per episode (`exclusion_reasons` in `meta/episodes.jsonl`),
for failure analysis rather than training.

Paired episodes: only the persona input tells two users' demonstrations apart
when both were recorded on the same layout. The manifest and card list, per
task, the seeds with a usable episode for every user (paired) and those with
only some users (partial); `--paired` keeps only the paired seeds.

Every file of both sets is listed in `manifest.json` with its SHA-256, so a
download can be verified. Nothing is uploaded; see the card for the upload command.
"""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .episode import read_header
from .evidence import evaluation_fixture
from .export_lerobot import export
from .protocol import EVALUATION_ONLY, SPLITS, evaluation_only
from .registry import resolve
from .task_api import load_task

# Quality failures: kept in the flagged set. Other exclusions (another split, kinematic
# episodes in a physics build, unpaired seeds) are fine episodes that this build does not want.
FLAGGED = ("goal_not_met", "process_invalid", "unfaithful_execution")


def _sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def issues(result):
    """Every quality problem of an episode, in `FLAGGED` order; empty for a usable demonstration."""
    found = []
    if not result["outcome"]["personalized_success"]:
        found.append("goal_not_met")
    if not result["process"].get("validity", True):
        found.append("process_invalid")
    if result.get("physics") and result.get("execution", {}).get("faithful") is False:
        found.append("unfaithful_execution")
    return found


def select(result, require_physics=False, split=None):
    """Why an episode is excluded, or None if it belongs in the dataset."""
    if evaluation_fixture(result):
        return "evaluation_fixture"
    if split and result.get("seed") not in SPLITS[split]:
        return "other_split"
    if require_physics and not result.get("physics"):
        return "not_physics"
    found = issues(result)
    return found[0] if found else None


def pairing(task_key, seeds_by_persona):
    """Seeds with a usable episode for every user of the task, and those with only some."""
    personas = load_task(task_key).persona_ids()
    users = defaultdict(set)
    for persona, seed in seeds_by_persona:
        users[seed].add(persona)
    order = sorted(users, key=lambda s: (s is None, s))
    return {"personas": personas,
            "paired_seeds": [s for s in order if users[s] >= set(personas)],
            "partial_seeds": {str(s): sorted(users[s]) for s in order if not users[s] >= set(personas)}}


def build(run_dirs, out_dir, require_physics=False, split=None, paired=False, overwrite=False):
    if split in EVALUATION_ONLY:
        raise ValueError(f"The {split!r} split is evaluation-only and is never released as training data")
    out = Path(out_dir)
    # The manifest checksums every file under `out`, so stale files must not survive a rebuild.
    replace = out.exists() and any(out.iterdir())
    if replace and not (overwrite and (out / "manifest.json").exists()):
        raise FileExistsError(f"{out} is not empty; overwrite=True (--overwrite) replaces a previous build")
    chosen, flagged, excluded, held_out = defaultdict(list), defaultdict(list), Counter(), []
    for run_dir in run_dirs:
        for result_path in sorted(Path(run_dir).rglob("result.json")):
            result = json.loads(result_path.read_text())
            episode = next(iter(sorted(result_path.parent.glob("episode.*"))), None)
            episode_meta = read_header(episode)["meta"] if episode is not None else {}
            # The episode's own meta decides, in case result.json was edited or is stale.
            if evaluation_only(result) or evaluation_only(episode_meta):
                held_out.append(str(result_path.parent))
                continue
            reason = "missing_episode" if episode is None else select(result, require_physics, split)
            if evaluation_fixture(episode_meta):
                reason = "evaluation_fixture"
            if reason in FLAGGED:
                flagged[result["task"]].append((episode, issues(result)))
            if reason:
                excluded[reason] += 1
                continue
            chosen[result["task"]].append((episode, result["persona"], result.get("seed")))
    if held_out:
        test = SPLITS["test"]
        raise ValueError(f"{len(held_out)} episodes are on held-out test layouts (split 'test' or seeds "
                         f"{test.start}-{test.stop - 1}), which are evaluation-only; remove them from the inputs: "
                         + ", ".join(held_out[:5]) + (" ..." if len(held_out) > 5 else ""))
    by_number = lambda key: resolve(key).number
    pairs = {key: pairing(key, [(p, s) for _, p, s in chosen.get(key, [])])
             for key in sorted(set(chosen) | set(flagged), key=by_number)}
    if paired:
        for key, episodes in chosen.items():
            keep = [e for e in episodes if e[2] in pairs[key]["paired_seeds"]]
            if len(keep) < len(episodes):
                excluded["unpaired"] += len(episodes) - len(keep)
            chosen[key] = keep
    if replace:
        shutil.rmtree(out)
    tasks = {}
    for key in sorted((k for k, v in chosen.items() if v), key=by_number):
        tasks[key] = _summary(export([e for e, _, _ in chosen[key]], out / key))
    flagged_tasks = {}
    for key in sorted(flagged, key=by_number):
        reasons = {episode: {"exclusion_reasons": found} for episode, found in flagged[key]}
        flagged_tasks[key] = _summary(export(list(reasons), out / "flagged" / key, episode_fields=reasons))
        flagged_tasks[key]["reasons"] = dict(Counter(r for _, found in flagged[key] for r in found))
    files = {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": _sha256(p)}
             for p in sorted(out.rglob("*")) if p.is_file() and p.name not in ("manifest.json", "README.md")}
    manifest = {"format": "persona_robot_bench.dataset/1", "tasks": tasks, "flagged": flagged_tasks,
                "pairing": pairs, "excluded": dict(excluded), "require_physics": require_physics,
                "split": split, "paired": paired, "files": files}
    out.mkdir(parents=True, exist_ok=True)  # also emit a manifest when every input was excluded
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "README.md").write_text(card(manifest))
    return manifest


def _summary(info):
    return {"episodes": info["total_episodes"], "frames": info["total_frames"], "fps": info["fps"],
            "videos": sorted(k for k, f in info["features"].items() if f.get("dtype") == "video")}


def card(manifest):
    pairs, flagged = manifest.get("pairing", {}), manifest.get("flagged", {})
    seeds = lambda values: ", ".join(map(str, values)) or "-"

    def row(key):
        t = manifest["tasks"].get(key, {"episodes": 0, "frames": 0, "videos": []})
        p = pairs.get(key, {"paired_seeds": [], "partial_seeds": {}})
        partial = ", ".join(f"{s} ({'/'.join(users)})" for s, users in p["partial_seeds"].items()) or "-"
        return (f"| {key} | {t['episodes']} | {t['frames']} | "
                f"{', '.join(v.rsplit('.', 1)[-1] for v in t['videos']) or '-'} | {seeds(p['paired_seeds'])} | "
                f"{partial} | {flagged.get(key, {}).get('episodes', 0)} |")

    rows = "\n".join(row(key) for key in sorted(set(manifest["tasks"]) | set(pairs) | set(flagged),
                                                key=lambda k: resolve(k).number))
    excluded = ", ".join(f"{k}: {v}" for k, v in manifest["excluded"].items()) or "none"
    reasons = Counter()
    for t in flagged.values():
        reasons.update(t.get("reasons", {}))
    split, test = manifest.get("split"), SPLITS["test"]
    layouts = (f"the `{split}` split (seeds {SPLITS[split].start}–{SPLITS[split].stop - 1})" if split
               else "any non-test seed")
    paired = (" Only paired seeds are included (`--paired`)." if manifest.get("paired") else "")
    return f"""---
license: other
task_categories: [robotics]
tags: [LeRobot, humanoid, unitree-g1, personalization, isaac-sim]
---
# PersonaRobotBench demonstrations

Unitree G1 (29 DoF, three-finger hands) demonstrations for persona-conditioned
household tasks: the same instruction and initial scene, a different correct
outcome for each user. One LeRobot v2.1 dataset per task; the task string
carries the user's preferences, and `meta/episodes.jsonl` records the persona,
seed, policy and whether physics was simulated.

Every episode carries every persona conditioning form (`conditioning_forms` in
`meta/episodes.jsonl`: none, id, structured, text, and profile where the task has
it), and each form's task string is in `meta/tasks.jsonl` (`conditioning_tasks`
gives its index), so one dataset serves the whole conditioning ladder. Frames
use the form the demonstrator was recorded with. Reference goals are never included.

Demonstrations come from a privileged scripted expert with assisted
locomotion (kinematic pelvis) and assisted grasping (rigid attach within
3.5 cm). Physics: {"required" if manifest["require_physics"] else "not required (kinematic episodes may be included)"}.
Layouts: {layouts}; the test layouts (seeds {test.start}–{test.stop - 1}) are held out for evaluation.
Camera calibration (intrinsics, head-camera pose per frame, scene cameras) is in `meta/cameras.json`.

Paired seeds have a successful, faithful episode for every user of the task, so
the users' demonstrations differ only through the persona; partial seeds have
some users only.{paired}

| Task | Episodes | Frames | Cameras | Paired seeds | Partial seeds (users) | Flagged |
|---|---|---|---|---|---|---|
{rows}

Excluded from the main set (episodes by first reason): {excluded}.
Flagged set: failed and unfaithful episodes, in `flagged/<task>` with all their `exclusion_reasons` per
episode (episodes per reason: {", ".join(f"{k}: {v}" for k, v in sorted(reasons.items())) or "none"}). They are
for failure analysis and must not be used as demonstrations. Verify all files against `manifest.json` (SHA-256).

Upload (after review): `huggingface-cli upload <org>/<name> . . --repo-type dataset`
"""
