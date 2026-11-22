"""WLASL adapter preserving signer, gloss and variation as separate concepts."""
from .base import ManifestDataset


class WLASLDataset(ManifestDataset):
    name = "wlasl"
    route = "A"
    display_names = ("WLASL",)

    @staticmethod
    def index_annotations(glosses, source_url):
        rows = []
        for entry in glosses:
            for instance in entry["instances"]:
                if instance.get("signer_id") is None:
                    continue
                fps = instance.get("fps")
                start, end = instance.get("frame_start"), instance.get("frame_end")
                rows.append({
                    "sample_id": str(instance["video_id"]), "user_id": str(instance["signer_id"]),
                    "action": entry["gloss"], "source_file": instance["url"],
                    "start_time": (start - 1) / fps if fps and start and start > 0 else None,
                    "end_time": end / fps if fps and end and end > 0 else None,
                    "condition": {"variation_id": instance.get("variation_id")},
                    "split": instance.get("split"),
                    "available_modalities": ["rgb"], "available_user_metadata": [],
                    "media_status": "metadata_only",
                    "provenance": {"source_url": source_url, "annotation": dict(instance), "gloss": entry["gloss"]},
                })
        return rows
