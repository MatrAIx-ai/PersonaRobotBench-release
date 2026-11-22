"""Common serializable schema for synthetic outcomes and human execution style."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import math
from typing import Any

SCHEMA_VERSION = "1.1"


@dataclass
class PersonaSample:
    sample_id: str
    source_dataset: str
    user: dict[str, Any]
    task: dict[str, Any]
    observation: dict[str, Any] = field(default_factory=dict)
    target: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if not self.sample_id or not self.source_dataset or not self.user.get("user_id"):
            raise ValueError("Sample, dataset and persistent user identity are required")
        if not self.task.get("semantic_action"):
            raise ValueError("A documented semantic action is required")
        if not self.metadata.get("provenance"):
            raise ValueError("Source provenance is required")
        self.user.setdefault("explicit_persona", {})
        self.user.setdefault("history", [])
        self.user.setdefault("latent_style", None)
        self.metadata.setdefault("condition", {})
        if self.metadata.get("persona_scope") == "population_statistics_only" and self.user["explicit_persona"]:
            raise ValueError("Population statistics cannot supervise an individual")
        if self.user["explicit_persona"] and self.metadata.get("source_kind") != "synthetic":
            evidence = self.metadata.get("persona_evidence", {})
            for key in self.user["explicit_persona"]:
                item = evidence.get(key, {})
                if not item.get("source_url") or item.get("mapping") != "participant_id":
                    raise ValueError(f"Explicit persona {key!r} needs released participant mapping evidence")
                if "source_subject_id" in item and str(item["source_subject_id"]) != str(self.metadata.get("source_subject_id")):
                    raise ValueError(f"Explicit persona {key!r} belongs to a different source participant")
        for prefix in ("", "source_"):
            start, end = self.metadata.get(prefix + "start_time"), self.metadata.get(prefix + "end_time")
            for value in (start, end):
                if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0):
                    raise ValueError("Timestamps must be finite nonnegative seconds")
            if start is not None and end is not None and end <= start:
                raise ValueError("Clip end must follow start")

    @property
    def user_id(self):
        return self.user["user_id"]

    @property
    def semantic_action(self):
        return self.task["semantic_action"]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**deepcopy(value))

    @classmethod
    def from_index(cls, dataset, row, license_note=None):
        """Normalize a sourced dataset index without inventing missing metadata."""
        if "user" in row:
            sample = cls.from_dict(row)
            if sample.source_dataset != dataset:
                raise ValueError("Manifest dataset does not match sample dataset")
            return sample
        for name in ("sample_id", "user_id", "action"):
            if row.get(name) is None or not str(row[name]).strip():
                raise ValueError(f"A released nonempty {name} is required")
        metadata = deepcopy(row.get("metadata", {}))
        # Preserve unknown fields, original value types, and verbatim source IDs.
        # This archival view is deliberately NOT a model-facing persona input.
        metadata["source_index_record"] = deepcopy(row)
        media_status = row.get("media_status", "metadata_only")
        if media_status == "downloaded_verified":
            media_status = "media_verified"
        metadata.update({
            "source_subject_id": row.get("source_subject_id", row["user_id"]),
            "license": row.get("license", license_note),
            "provenance": deepcopy(row.get("provenance", {})),
            "media_status": media_status,
            "start_time": row.get("start_time"), "end_time": row.get("end_time"),
            "source_file": row.get("source_file"),
        })
        provenance = metadata["provenance"]
        if provenance.get("source_video_id"):
            metadata.setdefault("source_video_id", provenance["source_video_id"])
        for boundary in ("start_time", "end_time"):
            if "clip_" + boundary in row:
                metadata[boundary] = row["clip_" + boundary]
                metadata["source_" + boundary] = row.get(boundary)
            if "source_" + boundary in provenance:
                metadata["source_" + boundary] = provenance["source_" + boundary]
        metadata["timestamp_scope"] = "local_selected_file"
        for name in ("persona_evidence", "persona_scope", "condition", "source_kind", "source_video_id", "split"):
            if name in row:
                metadata[name] = deepcopy(row[name])
        metadata["available_user_metadata"] = row.get("available_user_metadata", [])
        source_record = provenance.get("source_record", {})
        if isinstance(source_record, dict) and "split" in source_record:
            metadata.setdefault("split", source_record["split"])
        if provenance.get("source_partition"):
            metadata.setdefault("split", provenance["source_partition"])
        if dataset == "epic_kitchens":
            annotation_file = provenance.get("annotation_url", "").rsplit("/", 1)[-1]
            if annotation_file in ("EPIC_100_train.csv", "EPIC_100_validation.csv", "EPIC_100_test_timestamps.csv"):
                metadata.setdefault("split", annotation_file.removeprefix("EPIC_100_").removesuffix(".csv").removesuffix("_timestamps"))
                metadata["split_evidence"] = {"annotation_url": provenance["annotation_url"], "basis": "official annotation filename"}
            source_url = provenance.get("source_url", "")
            if "/videos/" in source_url:
                metadata["media_storage_split"] = source_url.split("/videos/", 1)[1].split("/", 1)[0]
        files = deepcopy(row.get("files", {}))
        if row.get("local_path"):
            files.setdefault("video", row["local_path"])
        elif media_status == "media_verified" and row.get("source_file"):
            source_file = row["source_file"]
            if not source_file.startswith(("https://", "http://")):
                modality = "video" if source_file.lower().endswith((".mp4", ".avi", ".mkv", ".mov")) else "motion"
                files.setdefault(modality, source_file)
        if row.get("instruction"):
            metadata.setdefault("instruction_source", row.get("instruction_source", "benchmark_template"))
        target = deepcopy(row.get("target", {"behavior": {}, "motion": {}}))
        if "target" not in row:
            if files.get("video"):
                target["behavior"] = {"demonstration_file": files["video"], "kind": "observed_human_demonstration"}
            motion_file = files.get("motion", files.get("skeleton"))
            if motion_file:
                target["motion"] = {"file": motion_file, "kind": "released_human_motion", "retargeted": False}
        return cls(
            sample_id=str(row["sample_id"]), source_dataset=dataset,
            user={"user_id": str(row["user_id"]), "explicit_persona": deepcopy(row.get("explicit_persona", {})),
                  "history": deepcopy(row.get("history", [])),
                  "latent_style": deepcopy(row.get("latent_style"))},
            task={"instruction": row.get("instruction"), "semantic_action": str(row["action"])},
            observation={"modalities": row.get("available_modalities", []), "files": files},
            target=target, metadata=metadata,
        )
