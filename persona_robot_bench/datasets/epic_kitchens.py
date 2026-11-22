"""Native EPIC annotation import plus bounded manifest access."""
from .base import ManifestDataset


def seconds(timestamp):
    h, m, s = map(float, timestamp.split(":"))
    return 3600 * h + 60 * m + s


class EPICKitchensDataset(ManifestDataset):
    name = "epic_kitchens"
    display_names = ("EPIC-KITCHENS-100",)
    route = "A"

    @staticmethod
    def index_annotations(rows, source_url):
        return [{
            "sample_id": row["narration_id"], "user_id": row["participant_id"],
            "action": f"{row['verb']} {row['noun']}", "source_file": row["video_id"],
            "source_video_id": row["video_id"], "start_time": seconds(row["start_timestamp"]),
            "end_time": seconds(row["stop_timestamp"]),
            "available_modalities": ["rgb"], "available_user_metadata": [],
            "media_status": "metadata_only", "metadata": {"narration": row["narration"],
                "verb": row["verb"], "noun": row["noun"]},
            "provenance": {"source_url": source_url, "annotation": dict(row)},
        } for row in rows]
