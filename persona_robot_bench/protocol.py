"""Fixed evaluation protocol: which episodes a benchmark run consists of."""
from dataclasses import asdict, dataclass

from .registry import all_tasks, resolve

# Seed 0 is the canonical authored layout; other seeds are randomized layouts.
# `train` layouts are for demonstrations; `test` layouts are held out: evaluation and
# expert reference scores only, never released as training data.
SPLITS = {
    "smoke": range(0, 2),
    "dev": range(0, 10),
    "train": range(100, 1000),
    "test": range(1000, 1050),
}
EVALUATION_ONLY = ("test",)
TRACKS = ("skill", "hybrid", "ee", "joint")


@dataclass(frozen=True)
class EpisodeSpec:
    task: str
    persona: str
    seed: int
    conditioning: str = "structured"
    track: str = "skill"
    split: str = "dev"

    @property
    def episode_id(self):
        return f"{self.task}-{self.persona}-{self.conditioning}-{self.track}-s{self.seed:04d}"

    def to_dict(self):
        return asdict(self) | {"episode_id": self.episode_id}


def make_suite(split="dev", tasks=None, conditioning=("structured",), track="skill", personas=None, trials=None):
    """All (task, persona, seed, conditioning) episodes of a split, in a stable order."""
    from .task_api import load_task
    seeds = split_seeds(split, trials=trials)
    specs = []
    for entry in ([resolve(t) for t in tasks] if tasks else all_tasks()):
        task = load_task(entry.key)
        for persona in personas or task.persona_ids():
            for mode in conditioning:
                for seed in seeds:
                    specs.append(EpisodeSpec(entry.key, persona, seed, mode, track, split))
    return specs


def split_seeds(split=None, seeds=None, trials=None):
    """Seeds of a run: `seeds` if given (each must belong to `split`), else the split's first `trials`."""
    if seeds is None:
        seeds = SPLITS[split] if split else [0]
    elif split:
        outside = [s for s in seeds if s not in SPLITS[split]]
        if outside:
            span = SPLITS[split]
            raise ValueError(f"Seeds {outside} are not in the {split!r} split ({span.start}-{span.stop - 1})")
    return list(seeds)[: trials or None]


def evaluation_only(meta):
    """True for an episode on a held-out layout, by its split label or, if mislabelled, its seed."""
    seed = meta.get("seed")
    held_out_seed = seed is not None and any(int(seed) in SPLITS[s] for s in EVALUATION_ONLY)
    return meta.get("split") in EVALUATION_ONLY or held_out_seed


def time_limit_s(task):
    return float(task.spec.get("episode", {}).get("time_limit_s", 120.0))
