"""State-based behaviour cloning on the hybrid track, with and without persona input.

    python -m persona_robot_bench.baselines.bc train datasets/prb-v1 --out runs/bc/persona
    python -m persona_robot_bench.baselines.bc train datasets/prb-v1 --out runs/bc/blind --blind
    python -m persona_robot_bench.baselines.bc eval runs/bc/persona runs/bc/blind --seeds 0-5 --out runs/bc/eval

An MLP maps the state a LeRobot export provides (`observation.state`: the 43
joints; `observation.base_pose`; `observation.environment_state`: object poses
and fixture values, zero-padded to the widest task; which hands hold something)
plus a one-hot of the task and, unless `--blind`, a one-hot of the user id (the
`id` conditioning form) to the next hybrid-track action (`env.py`): joint
targets, predicted as the change from the current joints (targets stay close to
the joints, so the change is the informative part and normalizes well); the
base command, as the change from the current base (x, y, yaw, pelvis height,
lean); each hand's grip; and the task's assisted commands (lift-table height,
garment folds), zero-padded to the widest task.

Only `train` needs torch. The weights are saved as NumPy arrays and evaluation
runs the MLP in NumPy, so it runs wherever the kinematic backend does. Reading
an export needs pyarrow; `features` caches the assembled arrays for a Python
without it (on unicorn, the Isaac Sim Python has torch but no pyarrow).

Evaluation rolls the policy out on the hybrid track of the kinematic backend,
`PersonaEnv(task, KinematicBackend(task), track="hybrid")`, and scores it with
`report.py`: the persona model sees the `id` form, the blind one `none`, so the
report's blind gap compares them. The hybrid track has the assisted base, grasp
and fixtures the demonstrations use, so the expert's own recorded actions
replayed on it reproduce its outcomes (`replay.hybrid_actions`). The policy
ends an episode after 1.25 times its task's longest demonstration. Validation
holds out, per task and user with two or more episodes, the one on the highest
seed.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..control import g1
from ..export_lerobot import JOINT_ORDER

FORMAT = "persona_robot_bench.bc/2"
POLICY = "bc"
TRACK = "hybrid"
COLUMNS = ("observation.state", "observation.base_pose", "observation.environment_state", "action",
           "action.base_pose", "action.grip", "action.assist")
BASE_KEYS = ("x", "y", "yaw", "pelvis_z", "pitch")
LEGS = set(g1.LEG["left"] + g1.LEG["right"])
HORIZON_MARGIN = 1.25
INPUT_STD_FLOOR, OUTPUT_STD_FLOOR, INPUT_CLIP = 1e-2, 1e-3, 10.0


# ---------------------------------------------------------------- data
def dataset_dirs(root):
    """LeRobot datasets under `root`: itself, or one per task as `dataset.py` writes them.
    The flagged set (`flagged/<task>`) is one level deeper and never read."""
    root = Path(root)
    if (root / "meta" / "info.json").exists():
        return [root]
    return sorted(p.parent.parent for p in root.glob("*/meta/info.json"))


def load_lerobot(root):
    """Episodes of a LeRobot export: per-frame arrays of `COLUMNS` plus task, user, seed and fps."""
    import pyarrow.parquet as pq
    episodes = []
    for folder in dataset_dirs(root):
        info = json.loads((folder / "meta" / "info.json").read_text())
        for line in (folder / "meta" / "episodes.jsonl").read_text().splitlines():
            meta = json.loads(line)
            index = meta["episode_index"]
            present = [k for k in COLUMNS if k in info["features"]]
            table = pq.read_table(folder / info["data_path"].format(
                episode_chunk=index // info["chunks_size"], episode_index=index), columns=present)
            arrays = {}
            for key in present:
                column = table.column(key).combine_chunks()
                arrays[key] = np.asarray(column.flatten(), np.float32).reshape(len(column), column.type.list_size)
            rows = len(arrays["action"])
            arrays.setdefault("action.grip", np.zeros((rows, 2), np.float32))
            arrays.setdefault("action.assist", np.zeros((rows, 0), np.float32))
            user = ((meta.get("conditioning_forms") or {}).get("id") or {}).get("user_id")
            episodes.append({"task": meta["task"], "persona": meta["persona"], "seed": meta.get("seed"),
                             "user": user or f"{meta['task']}:{meta['persona']}", "fps": info["fps"],
                             "source": f"{folder}#{index}", **arrays})
    if not episodes:
        raise FileNotFoundError(f"No LeRobot dataset under {root}")
    return episodes


def save_features(episodes, path):
    """Cache `load_lerobot` output as one .npz (for a Python without pyarrow)."""
    meta = [{k: v for k, v in e.items() if k not in COLUMNS} for e in episodes]
    arrays = {f"{i}__{k}": e[k] for i, e in enumerate(episodes) for k in COLUMNS}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **arrays)
    return Path(path)


def load(data):
    """Episodes from a LeRobot export directory or a `features` .npz."""
    if Path(data).suffix != ".npz":
        return load_lerobot(data)
    with np.load(data, allow_pickle=False) as f:
        meta = json.loads(str(f["__meta__"]))
        return [dict(m, **{k: f[f"{i}__{k}"] for k in COLUMNS}) for i, m in enumerate(meta)]


class Spec:
    """Layout of the input vector: continuous state first (normalized), then the one-hots."""

    def __init__(self, tasks, users, env_width, persona, assist_width=0):
        self.tasks, self.users, self.env_width, self.persona = list(tasks), list(users), int(env_width), bool(persona)
        self.assist_width = int(assist_width)

    @classmethod
    def fit(cls, episodes, persona=True):
        return cls(sorted({e["task"] for e in episodes}), sorted({e["user"] for e in episodes}) if persona else [],
                   max(e["observation.environment_state"].shape[1] for e in episodes), persona,
                   max(e["action.assist"].shape[1] for e in episodes))

    def to_dict(self):
        return {"tasks": self.tasks, "users": self.users, "env_width": self.env_width, "persona": self.persona,
                "assist_width": self.assist_width}

    @property
    def continuous(self):
        return len(JOINT_ORDER) + 7 + self.env_width + 2

    @property
    def dim(self):
        return self.continuous + len(self.tasks) + len(self.users)

    @property
    def outputs(self):
        """Joint-target change, base change, grips, assisted commands."""
        return len(JOINT_ORDER) + len(BASE_KEYS) + 2 + self.assist_width

    def vectors(self, task, joints, base, env, hold, user=None):
        """[T, dim] inputs; an unknown user (or the `none` form) gives an all-zero user one-hot."""
        joints, base = np.asarray(joints, np.float64), np.asarray(base, np.float64)
        env = np.nan_to_num(np.asarray(env, np.float64).reshape(len(joints), -1))
        if env.shape[1] > self.env_width:
            raise ValueError(f"{task} has {env.shape[1]} object-state values; the model was trained on {self.env_width}")
        parts = [joints, base, np.pad(env, ((0, 0), (0, self.env_width - env.shape[1]))),
                 np.asarray(hold, np.float64).reshape(len(joints), 2), _one_hot(self.tasks, task, len(joints))]
        if self.persona:
            parts.append(_one_hot(self.users, user, len(joints)))
        return np.concatenate(parts, axis=1)


def _one_hot(vocabulary, value, rows):
    out = np.zeros((rows, len(vocabulary)))
    if value in vocabulary:
        out[:, vocabulary.index(value)] = 1.0
    return out


def base_vector(poses):
    """[T, 5] (x, y, yaw, pelvis_z, pitch) from pelvis poses (xyz + wxyz)."""
    from ..replay import base_from_pose
    return np.array([[b[k] for k in BASE_KEYS] for b in map(base_from_pose, np.asarray(poses, np.float64))])


def training_arrays(episodes, spec):
    """Inputs, labels (the next step's action: joint-target change from the current joints, base
    change, grips, assisted commands) and episode index per frame."""
    inputs, labels, groups = [], [], []
    for i, e in enumerate(episodes):
        joints, n = e["observation.state"], len(e["observation.state"])
        nxt = np.minimum(np.arange(n) + 1, n - 1)
        hold = e["action.grip"]
        inputs.append(spec.vectors(e["task"], joints, e["observation.base_pose"],
                                   e["observation.environment_state"], hold, e["user"]))
        base = base_vector(e["action.base_pose"]) - base_vector(e["observation.base_pose"])
        base[:, 2] = (base[:, 2] + np.pi) % (2 * np.pi) - np.pi
        assist = np.pad(e["action.assist"][nxt], ((0, 0), (0, spec.assist_width - e["action.assist"].shape[1])))
        labels.append(np.concatenate([e["action"][nxt].astype(np.float64) - joints, base, hold[nxt], assist], axis=1))
        groups.append(np.full(n, i))
    return np.concatenate(inputs), np.concatenate(labels), np.concatenate(groups)


def validation_episodes(episodes):
    """Per task and user with two or more episodes, the one on the highest seed (a layout not trained on)."""
    groups = defaultdict(list)
    for i, e in enumerate(episodes):
        groups[(e["task"], e["persona"])].append(i)
    return sorted(max(members, key=lambda i: (episodes[i]["seed"] or 0, i))
                  for members in groups.values() if len(members) > 1)


def observation_vector(spec, task, observation):
    """The input vector for a live `PersonaEnv` observation, laid out as the export lays out a frame."""
    from ..control.motion import base_pose_matrix
    from ..kinematics import matrix_to_quat
    robot = observation["robot"]
    q = dict(zip(robot["joint_names"], robot["joint_positions_rad"]))
    base = base_pose_matrix(robot["base"])
    objects = observation["objects"]
    env = [v for n in task.object_names for v in [*objects[n]["position"], *objects[n]["orientation_wxyz"]]]
    env += [objects.get(n, {}).get("joint_position", math.nan) for n in task.fixture_names]
    hold = [float(side in robot.get("held", {}) or side in robot.get("handles", {})) for side in ("left", "right")]
    user = (observation.get("persona") or {}).get("user_id")
    return spec.vectors(task.key, [[q[j] for j in JOINT_ORDER]], [[*base[:3, 3], *matrix_to_quat(base[:3, :3])]],
                        [env], [hold], user)[0]


# ---------------------------------------------------------------- model (NumPy)
def normalize(inputs, norms, continuous):
    """Standardize the continuous part (clipped, for states unlike any in training); one-hots stay."""
    scaled = np.clip((inputs[:, :continuous] - norms["x_mean"]) / norms["x_std"], -INPUT_CLIP, INPUT_CLIP)
    return np.concatenate([scaled, inputs[:, continuous:]], axis=1)


class Model:
    """MLP weights, normalization and per-task horizons; `predict` runs in NumPy."""

    def __init__(self, spec, layers, norms, horizon_s, info=None):
        self.spec, self.layers, self.horizon_s, self.info = spec, layers, dict(horizon_s), dict(info or {})
        self.norms = {k: np.asarray(v, np.float64) for k, v in norms.items()}

    def predict(self, inputs):
        """Actions [N, spec.outputs] (see `training_arrays`) for raw input vectors [N, dim]."""
        h = normalize(inputs, self.norms, self.spec.continuous)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h * self.norms["y_std"] + self.norms["y_mean"]

    def save(self, path):
        meta = {"format": FORMAT, "spec": self.spec.to_dict(), "horizon_s": self.horizon_s, "info": self.info,
                "layers": len(self.layers)}
        arrays = {f"w{i}": w for i, (w, _) in enumerate(self.layers)} | {f"b{i}": b for i, (_, b) in enumerate(self.layers)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, __meta__=np.array(json.dumps(meta, default=float)), **arrays, **self.norms)
        return Path(path)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with np.load(path / "policy.npz" if path.is_dir() else path, allow_pickle=False) as f:
            meta = json.loads(str(f["__meta__"]))
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} checkpoint")
            layers = [(f[f"w{i}"], f[f"b{i}"]) for i in range(meta["layers"])]
            norms = {k: f[k] for k in ("x_mean", "x_std", "y_mean", "y_std")}
        return cls(Spec(**meta["spec"]), layers, norms, meta["horizon_s"], meta["info"])


class BCPolicy:
    """Hybrid-track policy: joint targets = current joints + predicted change (within joint limits),
    base = current base + predicted change, grips, and the task's assisted commands (sent when they
    change)."""
    privileged = False

    def __init__(self, model, task):
        from ..replay import assist_commands
        self.model, self.task = model, task
        joints = g1.model().joints
        self.low = np.array([joints[j]["lower"] for j in JOINT_ORDER])
        self.high = np.array([joints[j]["upper"] for j in JOINT_ORDER])
        self.assist = assist_commands(task)
        self.sent = None

    def reset(self):
        self.sent = None

    def __call__(self, observation):
        if observation["time_s"] >= self.model.horizon_s.get(self.task.key, math.inf):
            return {"done": True}
        robot = observation["robot"]
        q = dict(zip(robot["joint_names"], robot["joint_positions_rad"]))
        current = np.array([q[j] for j in JOINT_ORDER])
        out = self.model.predict(observation_vector(self.model.spec, self.task, observation)[None])[0]
        n = len(JOINT_ORDER)
        targets = np.clip(current + out[:n], self.low, self.high)
        base = {k: robot["base"].get(k, 0.0) + float(d) for k, d in zip(BASE_KEYS, out[n:n + len(BASE_KEYS)])}
        grips = out[n + len(BASE_KEYS):n + len(BASE_KEYS) + 2]
        action = {"joint_targets_rad": {j: float(v) for j, v in zip(JOINT_ORDER, targets) if j not in LEGS},
                  "base": base, "left_grip": float(grips[0]), "right_grip": float(grips[1])}
        commands = out[n + len(BASE_KEYS) + 2:][:len(self.assist)]
        if self.sent is None:
            self.sent = self._current_commands(observation)
        for name, value in zip(self.assist, commands):
            if name == "table_height_m":
                if abs(value - self.sent[name]) > 0.005:
                    action["table_height_m"] = self.sent[name] = float(value)
            elif (value >= 0.5) != self.sent[name]:
                self.sent[name] = bool(value >= 0.5)
                action.setdefault("fold", {})[name.split(":", 1)[1]] = self.sent[name]
        return action

    def _current_commands(self, observation):
        from ..replay import table_height
        objects = observation["objects"]
        current = {}
        for name in self.assist:
            if name == "table_height_m":
                current[name] = table_height(self.task, objects) or 0.0
            else:
                angles = objects.get(name.split(":", 1)[1], {}).get("fold_angles_rad", {}).values()
                current[name] = any(abs(a) > 1.0 for a in angles)
        return current


def horizons(episodes):
    """Episode length per task: HORIZON_MARGIN times its longest demonstration."""
    longest = defaultdict(float)
    for e in episodes:
        longest[e["task"]] = max(longest[e["task"]], len(e["observation.state"]) / e["fps"])
    return {task: HORIZON_MARGIN * s for task, s in longest.items()}


def offline_metrics(model, episodes, inputs, labels, groups):
    """Action error on training and validation frames, the error of holding the current joints (the
    reference a useful model must beat), and how much the user input moves the actions."""
    val = np.isin(groups, validation_episodes(episodes))
    joints = len(JOINT_ORDER)  # errors in rad, on the joint targets
    predicted, labels = model.predict(inputs)[:, :joints], labels[:, :joints]
    error, hold = ((predicted - labels) ** 2).mean(axis=1), (labels ** 2).mean(axis=1)
    rmse = lambda mask, e=error: float(np.sqrt(e[mask].mean())) if mask.any() else None
    per_task = {}
    for task in model.spec.tasks:
        mask = val & np.isin(groups, [i for i, e in enumerate(episodes) if e["task"] == task])
        per_task[task] = rmse(mask)
    # Swap each frame's user for another user of the same task the model knows.
    spec, effect = model.spec, []
    if spec.persona:
        offset = spec.continuous + len(spec.tasks)
        frames = val if val.any() else np.ones(len(inputs), bool)
        for i in np.unique(groups[frames]):
            e = episodes[i]
            others = [u for u in spec.users if u.split(":")[0] == e["task"] and u != e["user"]]
            mask = frames & (groups == i)
            for other in others:
                swapped = inputs[mask].copy()
                swapped[:, offset:] = 0.0
                swapped[:, offset + spec.users.index(other)] = 1.0
                effect.append(np.abs(model.predict(swapped)[:, :joints] - predicted[mask]).mean())
    return {"train_frames": int((~val).sum()), "val_frames": int(val.sum()),
            "train_episodes": int(len(np.unique(groups[~val]))), "val_episodes": int(len(np.unique(groups[val]))),
            "train_rmse_rad": rmse(~val), "val_rmse_rad": rmse(val), "val_rmse_rad_hold": rmse(val, hold),
            "val_rmse_rad_per_task": per_task,
            "persona_effect_rad": float(np.mean(effect)) if effect else (0.0 if not spec.persona else None)}


# ---------------------------------------------------------------- training (torch)
def train(data, out, persona=True, steps=4000, batch=256, hidden=256, depth=3, lr=1e-3, weight_decay=1e-4,
          seed=0, device=None):
    """Fit the MLP on the training episodes of `data`; writes `policy.npz` and `train.json` to `out`."""
    import torch
    episodes = load(data)
    spec = Spec.fit(episodes, persona)
    inputs, labels, groups = training_arrays(episodes, spec)
    fit = ~np.isin(groups, validation_episodes(episodes))
    n = spec.continuous
    norms = {"x_mean": inputs[fit, :n].mean(0), "x_std": np.maximum(inputs[fit, :n].std(0), INPUT_STD_FLOOR),
             "y_mean": labels[fit].mean(0), "y_std": np.maximum(labels[fit].std(0), OUTPUT_STD_FLOOR)}
    normalized = normalize(inputs, norms, n)
    targets = (labels - norms["y_mean"]) / norms["y_std"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    x = torch.as_tensor(normalized[fit], dtype=torch.float32, device=device)
    y = torch.as_tensor(targets[fit], dtype=torch.float32, device=device)
    x_val = torch.as_tensor(normalized[~fit], dtype=torch.float32, device=device)
    y_val = torch.as_tensor(targets[~fit], dtype=torch.float32, device=device)
    sizes = [spec.dim] + [hidden] * depth + [spec.outputs]
    modules = []
    for i in range(len(sizes) - 1):
        modules += [torch.nn.Linear(sizes[i], sizes[i + 1])] + ([torch.nn.ReLU()] if i < len(sizes) - 2 else [])
    net = torch.nn.Sequential(*modules).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator(device=device).manual_seed(seed)
    curve = []
    for step in range(1, steps + 1):
        index = torch.randint(0, len(x), (batch,), device=device, generator=generator)
        loss = torch.nn.functional.mse_loss(net(x[index]), y[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            with torch.no_grad():
                val_loss = torch.nn.functional.mse_loss(net(x_val), y_val).item() if len(x_val) else None
            curve.append({"step": step, "train_loss": loss.item(), "val_loss": val_loss})
    linear = [m for m in net if isinstance(m, torch.nn.Linear)]
    layers = [(m.weight.detach().cpu().double().numpy().T, m.bias.detach().cpu().double().numpy()) for m in linear]
    info = {"data": str(data), "persona": persona, "steps": steps, "batch": batch, "hidden": hidden, "depth": depth,
            "lr": lr, "weight_decay": weight_decay, "seed": seed, "device": str(device),
            "episodes": [{k: e[k] for k in ("task", "persona", "seed", "source")} for e in episodes],
            "validation": validation_episodes(episodes)}
    model = Model(spec, layers, norms, horizons(episodes), info)
    out = Path(out)
    model.save(out / "policy.npz")
    metrics = dict(offline_metrics(model, episodes, inputs, labels, groups), curve=curve, **info)
    (out / "train.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n")
    return metrics


# ---------------------------------------------------------------- evaluation
def evaluate(model_dirs, out, seeds=(0,), split="dev", tasks=None, compare=()):
    """Roll each model out on the hybrid track for its tasks and users; skips episodes already scored.
    `compare`: more training outputs (e.g. other training seeds) for the offline table only."""
    from ..backends.kinematic import KinematicBackend
    from ..env import PersonaEnv
    from ..experts import run_episode
    from ..protocol import split_seeds
    from ..task_api import load_task
    seeds, out, results = split_seeds(split, list(seeds)), Path(out), []
    for model_dir in model_dirs:
        model = Model.load(model_dir)
        mode, variant = ("id" if model.spec.persona else "none"), Path(model_dir).name
        for key in tasks or model.spec.tasks:
            task = load_task(key)
            env, policy = PersonaEnv(task, KinematicBackend(task), track=TRACK), BCPolicy(model, task)
            for persona in task.persona_ids():
                for seed in seeds:
                    path = out / variant / key / f"{key}-{persona}-{mode}-{TRACK}-s{seed:04d}" / "result.json"
                    if not path.exists():
                        episode = run_episode(env, policy, persona, seed, mode, split, POLICY, max_actions=10 ** 6)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(dict(episode.outcome, variant=variant), indent=1, default=float) + "\n")
                    results.append(json.loads(path.read_text()))
                    o = results[-1]["outcome"]
                    print(f"{variant:8s} {key:9s} {persona} s{seed}: personalized_success={o['personalized_success']} "
                          f"duration={results[-1]['duration_s']:.1f}s failed={o['failed_checks']}", flush=True)
    write_report(out, [*model_dirs, *compare], results, seeds)
    return results


def rollout_persona_effect(results):
    """Per variant, the mean difference in total palm path between a task's users on the same layout:
    the closed-loop effect of the persona input (exactly 0 for a policy that ignores the user)."""
    paths = defaultdict(dict)
    for r in results:
        m = r["process"].get("metrics", {})
        paths[(r.get("variant"), r["task"], r["seed"])][r["persona"]] = \
            m.get("left_palm_path_m", 0.0) + m.get("right_palm_path_m", 0.0)
    effect = defaultdict(list)
    for (variant, _, _), users in paths.items():
        values = list(users.values())
        effect[variant] += [abs(a - b) for i, a in enumerate(values) for b in values[i + 1:]]
    return {variant: float(np.mean(e)) if e else None for variant, e in effect.items()}


def write_report(out, model_dirs, results, seeds):
    """`report.json` and `report.md`: offline action error per training run and rollout scores."""
    from ..report import summarize, to_markdown
    training = {}
    for model_dir in model_dirs:
        path = Path(model_dir) / "train.json"
        training[Path(model_dir).name] = json.loads(path.read_text()) if path.exists() else {}
    summary = summarize(results)
    trained_seeds = sorted({e["seed"] for t in training.values() for e in t.get("episodes", []) if e["seed"] is not None})
    report = {"format": "persona_robot_bench.bc_report/1", "seeds": list(seeds), "trained_seeds": trained_seeds,
              "training": {k: {m: v for m, v in t.items() if m != "episodes"} for k, t in training.items()},
              "rollouts": summary, "rollout_persona_effect_m": rollout_persona_effect(results)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    (out / "report.md").write_text(_markdown(report, results, to_markdown(summary)))
    return report


def _markdown(report, results, rollout_table):
    f = lambda v, digits=3: "–" if v is None else f"{v:.{digits}f}"
    lines = ["# BC baseline (state-based, hybrid track)", "",
             "MLP from joints, base pose, object state and hand holds (+ task one-hot, + user-id one-hot unless blind) "
             "to the next hybrid-track action (joint targets, base, grips, assisted commands), trained on a LeRobot "
             "export (`persona_robot_bench.baselines.bc`).", "",
             "## Offline action error", "",
             "| Run | Persona input | Seed | Train episodes | Val episodes | Train RMSE (rad) | Val RMSE (rad) | "
             "Hold RMSE (rad) | Persona effect (rad) |", "|---|---|---|---|---|---|---|---|---|"]
    by_input = defaultdict(list)
    for name, t in report["training"].items():
        by_input["user id" if t.get("persona") else "none"].append(t.get("val_rmse_rad"))
        lines.append(f"| {name} | {'user id' if t.get('persona') else 'none'} | {t.get('seed', '–')} | "
                     f"{t.get('train_episodes', '–')} | {t.get('val_episodes', '–')} | {f(t.get('train_rmse_rad'))} | "
                     f"{f(t.get('val_rmse_rad'))} | {f(t.get('val_rmse_rad_hold'))} | {f(t.get('persona_effect_rad'))} |")
    means = "; ".join(f"{k}: {f(float(np.mean(v)), 4)} over {len(v)} run(s)" for k, v in by_input.items()
                      if None not in v)
    lines += ["", f"Mean validation RMSE by persona input: {means or '–'}.", "",
              "Hold: the error of keeping the current joints as targets. Persona effect: mean change of the "
              "predicted joint targets when the user input is swapped to the task's other user (0 without "
              "persona input). Validation: per task and user with two or more episodes, the one on the highest "
              "seed.", "",
              "## Rollouts (kinematic backend, hybrid track)", "",
              f"Dev seeds {', '.join(map(str, report['seeds']))}; seeds in the training data: "
              f"{', '.join(map(str, report['trained_seeds'])) or '–'}.", "", rollout_table,
              "| Variant | Task | User | Episodes | Personalized success | Validity | Pref. satisfaction |",
              "|---|---|---|---|---|---|---|"]
    rows = defaultdict(list)
    for r in results:
        rows[(r.get("variant", r["conditioning"]), r["task"], r["persona"])].append(r)
    for (variant, task, persona), members in sorted(rows.items()):
        mean = lambda xs: (sum(xs) / len(xs)) if xs else None
        lines.append(f"| {variant} | {task} | {persona} | {len(members)} | "
                     f"{sum(bool(r['outcome']['personalized_success']) for r in members)}/{len(members)} | "
                     f"{sum(bool(r['outcome']['validity']) for r in members)}/{len(members)} | "
                     f"{f(mean([r['outcome']['preference_satisfaction'] for r in members if r['outcome']['preference_satisfaction'] is not None]), 2)} |")
    effect = ", ".join(f"{v} {f(e)} m" for v, e in sorted(report["rollout_persona_effect_m"].items()))
    lines += ["", f"Palm-path difference between the users of a task on the same layout (closed-loop effect of the "
              f"persona input): {effect}.",
              "", "The hybrid track has the assisted base, grasp and fixtures the demonstrations use; the expert's "
              "recorded actions replayed on it reproduce its outcomes, so the rollouts measure the policy.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- command line
def main(argv=None):
    from ..__main__ import _seeds
    parser = argparse.ArgumentParser(prog="python -m persona_robot_bench.baselines.bc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("features", help="cache an export's arrays as .npz (needs pyarrow, not torch)")
    p.add_argument("data")
    p.add_argument("--out", required=True)
    p = sub.add_parser("train", help="fit the MLP (needs torch)")
    p.add_argument("data", help="LeRobot export (a dataset build or one task) or a features .npz")
    p.add_argument("--out", required=True)
    p.add_argument("--blind", action="store_true", help="no persona input")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device")
    p.add_argument("--force", action="store_true", help="retrain even if --out has a policy")
    p = sub.add_parser("eval", help="roll trained models out on the hybrid track and write a report")
    p.add_argument("models", nargs="+", help="training output folders")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="0-2")
    p.add_argument("--split", default="dev")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--compare", nargs="*", default=[], help="more training outputs for the offline table only")
    args = parser.parse_args(argv)
    if args.command == "features":
        episodes = load_lerobot(args.data)
        print(f"{save_features(episodes, args.out)}: {len(episodes)} episodes")
    elif args.command == "train":
        if (Path(args.out) / "policy.npz").exists() and not args.force:
            print(f"{args.out} already has a policy; --force retrains")
            return
        metrics = train(args.data, args.out, persona=not args.blind, steps=args.steps, batch=args.batch,
                        hidden=args.hidden, depth=args.depth, lr=args.lr, seed=args.seed, device=args.device)
        print(json.dumps({k: v for k, v in metrics.items() if k not in ("curve", "episodes")}, indent=1, default=float))
    else:
        evaluate(args.models, args.out, _seeds(args.seeds), args.split, args.tasks, args.compare)
        print((Path(args.out) / "report.md").read_text())


if __name__ == "__main__":
    main()
