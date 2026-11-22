from abc import ABC, abstractmethod
from collections import Counter
import hashlib
import json
from pathlib import Path
from persona_robot_bench.persona.schema import PersonaSample
from persona_robot_bench.datasets.limits import manifest_sample_limit


class PersonaDataset(ABC):
    @abstractmethod
    def prepare(self): ...
    @abstractmethod
    def list_users(self): ...
    @abstractmethod
    def get_user_metadata(self, user_id): ...
    @abstractmethod
    def get_user_history(self, user_id): ...
    @abstractmethod
    def get_sample(self, sample_id): ...
    @abstractmethod
    def export_sample(self, sample_id): ...


class ManifestDataset(PersonaDataset):
    """Adapter for a bounded, provenance-bearing dataset index; never downloads implicitly."""
    name = ""
    route = ""

    def __init__(self, manifest, root="."):
        self.path = Path(manifest)
        self.root = Path(root).resolve()
        self.samples = {}
        self.manifest = {}
        self.manifest_sha256 = None

    def prepare(self):
        manifest_bytes = self.path.read_bytes()
        data = json.loads(manifest_bytes)
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if data["dataset"].lower().replace("-", "_") != self.name.lower().replace("-", "_"):
            # Accept canonical display names explicitly, not arbitrary dataset aliases.
            if data["dataset"] not in getattr(self, "display_names", ()):
                raise ValueError(f"Expected {self.name}, received {data['dataset']}")
        rows = data.get("samples", [])
        limit = manifest_sample_limit(data)
        if len(rows) > limit:
            raise ValueError(f"Manifest exceeds its declared {limit}-sample limit")
        samples = [PersonaSample.from_index(self.name, row, data.get("license")) for row in rows]
        if len({s.sample_id for s in samples}) != len(samples):
            raise ValueError("Duplicate sample IDs")
        self.samples = {s.sample_id: s for s in samples}
        self.manifest = data
        for sample in samples:
            if sample.metadata["media_status"] == "media_verified":
                files = sample.observation.get("files", {})
                if not files or any(not self.resolve_file(p).is_file() for p in files.values()):
                    raise ValueError(f"Verified sample has missing local media: {sample.sample_id}")
        return self

    def resolve_file(self, path):
        p = Path(path)
        return p if p.is_absolute() else self.root / p

    def list_users(self):
        return sorted({s.user_id for s in self.samples.values()})

    def get_user_metadata(self, user_id):
        profiles = [s.user["explicit_persona"] for s in self.samples.values() if s.user_id == user_id]
        if not profiles:
            raise KeyError(user_id)
        merged = {}
        for profile in profiles:
            for key, value in profile.items():
                if key in merged and merged[key] != value:
                    raise ValueError(f"Conflicting released metadata for {user_id}: {key}")
                merged[key] = value
        return merged

    def get_user_history(self, user_id):
        """Inventory only; use get_episode_conditioning for leakage-checked input."""
        return [s for s in self.samples.values() if s.user_id == user_id]

    def get_episode_conditioning(self, episode, channels=None, enrichment=None):
        from persona_robot_bench.persona.conditioning import build_conditioning, file_sha256
        if self.manifest_sha256 is None or file_sha256(self.path) != self.manifest_sha256:
            raise ValueError('Manifest changed after prepare; reload before building conditioning')
        return build_conditioning(list(self.samples.values()), episode, channels=channels,
            enrichment=enrichment, manifest_sha256=self.manifest_sha256, root=self.root)

    def get_sample(self, sample_id):
        return self.samples[sample_id]

    def export_sample(self, sample_id):
        return self.get_sample(sample_id).to_dict()

    def summary(self):
        return {"dataset": self.name, "samples": len(self.samples), "users": len(self.list_users()),
                "media_status": dict(Counter(s.metadata["media_status"] for s in self.samples.values()))}
