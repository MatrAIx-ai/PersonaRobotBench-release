#!/usr/bin/env python3
"""Download only the ten selected NTU RGB ZIP members through approved ROSE access.

Requires requests, ffmpeg and ffprobe. Credentials are read from an ignored,
owner-only JSON file; no cookies or authenticated download URLs are saved in
reports. HTTP range support is mandatory: the script never fetches a whole ZIP.
Original skeletons and RGB videos are never overwritten.
"""
import argparse
import datetime
import hashlib
import html
import io
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urljoin, urlsplit
import zipfile
import zlib

import requests

PORTAL = "https://rose1.ntu.edu.sg"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_request(session, method, url, **kwargs):
    if urlsplit(url).hostname != "rose1.ntu.edu.sg":
        raise RuntimeError("Refusing to send account session to a different host")
    response = session.request(method, url, timeout=90, allow_redirects=False, **kwargs)
    if response.is_redirect:
        location = urljoin(url, response.headers["Location"])
        response.close()
        if urlsplit(location).hostname != "rose1.ntu.edu.sg":
            raise RuntimeError("Unexpected external redirect; inspect approved portal manually")
        return official_request(session, "GET", location, **{
            k: v for k, v in kwargs.items() if k != "data"})
    if response.status_code not in (200, 206):
        code = response.status_code
        response.close()
        raise RuntimeError(f"Official portal returned HTTP {code}")
    return response


def login_and_find(session, credentials, archive_name):
    url = PORTAL + "/login/"
    page = official_request(session, "GET", url)
    match = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', page.text)
    if match is None:
        raise RuntimeError("Official login form schema changed")
    account = json.loads(credentials.read_text())["rose1.ntu.edu.sg"]
    official_request(session, "POST", url, data={
        "username": account["username"], "password": account["password"],
        "csrfmiddlewaretoken": match[1]}, headers={"Referer": url})
    page = official_request(session, "GET", PORTAL + "/dataset/actionRecognition/")
    expiry = re.search(r'Download\s*\(Expire On ([^)]+)\)',
                       re.sub(r'<[^>]+>', '', page.text))
    if expiry is None:
        raise RuntimeError("Approved dataset download permission is not visible")
    page = official_request(session, "GET", PORTAL + "/dataset/actionRecognition/download")
    for link, label in re.findall(r'<a\b[^>]*href=[\'"]([^\'"]+)[\'"][^>]*>([\s\S]*?)</a>', page.text):
        if re.sub(r'<[^>]+>', '', html.unescape(label)).strip() == archive_name:
            return urljoin(page.url, html.unescape(link)), expiry[1].strip()
    raise RuntimeError("Selected setup archive is absent from approved portal")


class AuthorizedRangeFile(io.RawIOBase):
    def __init__(self, session, url, size, max_bytes=100_000_000):
        self.session, self.url, self.size = session, url, size
        self.pos, self.transferred, self.max_bytes = 0, 0, max_bytes
        self.ranges = []

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if not 0 <= self.pos <= self.size:
            raise ValueError("ZIP seek outside archive")
        return self.pos

    def read(self, count=-1):
        count = min(self.size - self.pos, count if count >= 0 else self.size - self.pos)
        if count <= 0:
            return b""
        if count > 16_000_000 or self.transferred + count > self.max_bytes:
            raise RuntimeError("Bounded selective-transfer budget exceeded")
        start, end = self.pos, self.pos + count - 1
        response = official_request(self.session, "GET", self.url, stream=True,
                                    headers={"Range": f"bytes={start}-{end}"})
        if (response.status_code != 206 or
                response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"):
            response.close()
            raise RuntimeError("Server ignored exact range; refusing whole-archive fallback")
        data = response.raw.read(count + 1)
        response.close()
        if len(data) != count:
            raise RuntimeError("Truncated or oversized range response")
        self.pos += count
        self.transferred += count
        self.ranges.append({"start": start, "end": end, "bytes": count, "status": 206})
        return data


def check_video(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_streams", "-show_format", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=90, check=True)
    metadata = json.loads(probe.stdout)
    run = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
                         capture_output=True, text=True, timeout=90)
    if run.returncode or run.stderr.strip():
        raise RuntimeError("Video failed complete strict ffmpeg decode")
    stream = metadata["streams"][0]
    return {"bytes": path.stat().st_size, "sha256": sha(path),
            "duration_seconds": float(metadata["format"]["duration"]),
            "decoded_frames": int(stream["nb_read_frames"]),
            "fps": stream["avg_frame_rate"], "width": stream["width"], "height": stream["height"],
            "codec": stream["codec_name"], "full_decode": "PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--credentials", type=Path, default=Path(".tools/credentials/dataset_accounts.json"))
    args = parser.parse_args()
    root = args.root.resolve()
    credentials = args.credentials if args.credentials.is_absolute() else root / args.credentials
    if credentials.stat().st_mode & 0o077:
        raise RuntimeError("Credential file must be owner-only")
    manifest_path = root / "manifests/ntu120.json"
    manifest = json.loads(manifest_path.read_text())
    samples = manifest["samples"]
    if len(samples) != 10 or len({s["sample_id"] for s in samples}) != 10:
        raise ValueError("Exactly ten existing, unique sample IDs are required")
    setups = {s["condition"]["setup"].lower() for s in samples}
    if len(setups) != 1:
        raise ValueError("This bounded downloader supports one selected setup archive")
    archive_name = f"nturgbd_rgb_{next(iter(setups))}.zip"
    began = time.monotonic()
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    session = requests.Session()
    url, expiry = login_and_find(session, credentials, archive_name)
    response = official_request(session, "GET", url, stream=True)
    if response.headers.get("Accept-Ranges") != "bytes" or not response.headers.get("Content-Length"):
        response.close()
        raise RuntimeError("Archive size and byte-range support required before download")
    archive_size = int(response.headers["Content-Length"])
    response.close()  # Never consume the whole-archive response body.
    ranged = AuthorizedRangeFile(session, url, archive_size)
    archive = zipfile.ZipFile(ranged)
    selected = {}
    for sample in samples:
        names = [x for x in archive.infolist() if Path(x.filename).name == sample["sample_id"] + "_rgb.avi"]
        if len(names) != 1:
            raise RuntimeError("Expected exactly one RGB member per existing sample")
        selected[sample["sample_id"]] = names[0]
    if sum(x.compress_size for x in selected.values()) > 80_000_000:
        raise RuntimeError("Selected videos exceed this pilot's 80 MB media budget")
    print(json.dumps({"approved": True, "archive_bytes": archive_size,
                      "selected_compressed_bytes": sum(x.compress_size for x in selected.values())}), flush=True)
    target = root / "data/raw/ntu120/authorized_rgb"
    target.mkdir(parents=True, exist_ok=True)
    preview_dir = root / "data/pilot/ntu120/videos"
    preview_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for sample in samples:
        sid = sample["sample_id"]
        match = re.fullmatch(r'(S\d{3})(C\d{3})(P\d{3})(R\d{3})(A\d{3})', sid)
        if (match is None or match[3] != sample["user_id"] or
                match[5] != sample["provenance"]["source_action_class"]):
            raise ValueError("Persistent performer or semantic action ID mismatch")
        info = selected[sid]
        video = target / Path(info.filename).name
        reused = video.is_file()
        if not reused:
            payload = archive.read(info)  # zipfile verifies the released ZIP CRC.
            temporary = video.with_suffix(".part")
            temporary.write_bytes(payload)
            temporary.rename(video)
        if zlib.crc32(video.read_bytes()) != info.CRC:
            raise ValueError("Original RGB CRC differs from released ZIP member")
        check = check_video(video)
        if check["bytes"] != info.file_size:
            raise ValueError("Video size differs from original ZIP member")
        skeleton_path = root / sample["files"]["skeleton"]
        if sha(skeleton_path) != sample["provenance"]["skeleton_sha256"]:
            raise ValueError("Existing skeleton hash changed")
        skeleton_frames = int(skeleton_path.read_text().splitlines()[0])
        preview = preview_dir / (sid + ".mp4")
        if not preview.exists():
            temporary = preview.with_name(preview.stem + ".part.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(video), "-an",
                            "-vf", "scale=-2:540", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(temporary)],
                           capture_output=True, check=True, timeout=90)
            temporary.rename(preview)
        preview_check = check_video(preview)
        if preview_check["decoded_frames"] != check["decoded_frames"]:
            raise ValueError("Preview changed frame count")
        relative_video = str(video.relative_to(root))
        relative_preview = str(preview.relative_to(root))
        sample["files"].update(video=relative_video, video_preview=relative_preview)
        sample["available_modalities"] = ["skeleton_3d", "rgb"]
        sample["clip_start_time"] = 0.0
        sample["clip_end_time"] = check["duration_seconds"]
        # Do not infer skeleton timestamps from a video frame rate, even if counts agree.
        sample["provenance"].update(video_sha256=check["sha256"], rgb={
            "access_url": PORTAL + "/dataset/actionRecognition/",
            "archive_name": archive_name, "archive_bytes": archive_size,
            "archive_member": info.filename, "member_crc32": f"{info.CRC:08x}",
            "member_compressed_bytes": info.compress_size, "acquired_utc": stamp,
            "selection_rule": "Exact filename match to the ten already-selected skeleton sequence IDs.",
            "video_validation": check, "skeleton_frames": skeleton_frames,
            "video_skeleton_frame_count_equal": check["decoded_frames"] == skeleton_frames,
            "timing": "AVI container times apply to RGB only; no skeleton timestamp alignment is claimed.",
            "preview": {"local_path": relative_preview, **preview_check,
                        "transformation": "H.264 CRF23 yuv420p, resized to height 540; audio omitted; all RGB frames retained."}})
        source_files = sample["provenance"].setdefault("source_files", [])
        source_files[:] = [x for x in source_files if x.get("local_path") not in (relative_video, relative_preview)]
        source_files.extend([{"local_path": relative_video, "sha256": check["sha256"], "role": "released_rgb"},
                             {"local_path": relative_preview, "sha256": preview_check["sha256"], "role": "browser_preview_transcode"}])
        results.append({"sample_id": sid, "user_id": sample["user_id"], "action": sample["action"],
                        "archive_member": info.filename, "video": relative_video, **check,
                        "skeleton_frames": skeleton_frames, "frame_counts_match": check["decoded_frames"] == skeleton_frames,
                        "preview": relative_preview, "preview_bytes": preview_check["bytes"], "reused_original": reused})
        print(json.dumps({"sample_id": sid, "decoded_frames": check["decoded_frames"],
                          "skeleton_frames": skeleton_frames, "status": "PASS"}), flush=True)
    notes = manifest.setdefault("access_notes", [])
    notes[:] = [x for x in notes if "Raw RGB/depth/IR downloads normally require" not in x]
    new_note = ("Approved ROSE account used to acquire ten exact matching RGB AVI members from nturgbd_rgb_s018.zip "
                "through verified HTTP byte ranges. Complete ZIP, depth and IR were not downloaded. Original AVI retained; "
                "browser previews are explicitly marked transcodes. No participant demographics inferred.")
    if new_note not in notes:
        notes.append(new_note)
    write_json(manifest_path, manifest)
    report = {"status": "PASS", "checked_at_utc": stamp, "scope": "Authorized acquisition and complete decoding of ten selected RGB clips, preserving existing skeleton IDs",
              "access": {"portal": PORTAL + "/dataset/actionRecognition/", "approved": True,
                         "portal_expiry_display": expiry, "portal_timezone": "not specified by site"},
              "archive": {"name": archive_name, "bytes": archive_size, "members": len(archive.infolist()),
                          "selected_compressed_bytes": sum(x.compress_size for x in selected.values()),
                          "range_body_bytes_this_run": ranged.transferred, "range_requests_this_run": len(ranged.ranges),
                          "full_archive_downloaded": False},
              "samples": results, "runtime_seconds": time.monotonic() - began,
              "disk": {"original_rgb_bytes": sum(x["bytes"] for x in results),
                       "preview_bytes": sum(x["preview_bytes"] for x in results)},
              "limitations": ["No new per-participant demographics are used.",
                              "RGB and skeleton match exact sequence IDs; equal frame counts do not establish timestamp synchronization.",
                              "Kinect skeletons remain the preferred 3D source; RGB reconstruction is not required.",
                              "Academic noncommercial terms and redistribution/derived-dataset restrictions still apply. Raw and derived media stay ignored and local."]}
    write_json(target / "range_requests.json", ranged.ranges)
    with (target / "acquisition_runs.jsonl").open("a") as history:
        history.write(json.dumps(report) + "\n")
    write_json(root / "reports/ntu_authorized_pilot.json", report)
    lines = ["# Approved NTU RGB+D 120 pilot", "", f"Status: **PASS**. Checked {stamp}.", "",
             "The normal ROSE login now exposes approved downloads. Portal expiration: " + expiry + " (site timezone unspecified).",
             "", "Exactly the existing ten samples were retained: anonymous performers P008/P041, shared actions A061–A065, setup S018, camera C003, repetition R001.",
             "", f"The source ZIP is {archive_size:,} bytes; only {ranged.transferred:,} response-body bytes were read with strict HTTP 206 ranges in this run. The whole archive was never stored.",
             "", "Original AVI files were CRC-checked during extraction, SHA-256 recorded, and fully decoded by ffprobe and strict ffmpeg. All ten browser MP4 previews also fully decoded with unchanged frame counts.",
             "", "| Sequence | RGB frames | Skeleton frames | Duration (s) | Original bytes |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {x['sample_id']} | {x['decoded_frames']} | {x['skeleton_frames']} | {x['duration_seconds']:.3f} | {x['bytes']:,} |" for x in results]
    lines += ["", f"Retained original RGB: {report['disk']['original_rgb_bytes']:,} bytes. Browser previews: {report['disk']['preview_bytes']:,} bytes.",
              "", "The existing skeleton source and its unknown timestamps are unchanged. RGB duration is measured from the AVI container; frame-count equality alone is not claimed as synchronization. No body reconstruction is needed for the released Kinect skeletons. No depth/IR or complete dataset was downloaded.",
              "", "No sensitive attributes were inferred. Released performer IDs and action labels remain separate from temporary camera/setup/repetition conditions. Population statistics are not per-user supervision.",
              "", "Reproduce after account approval:", "", "```bash", "python3 scripts/ntu_authorized_download.py", "```", "",
              "Account values are loaded from `.tools/credentials/dataset_accounts.json` with owner-only permissions; cookie values and authenticated download endpoints are excluded from reports and Git.", "",
              "[Official dataset and usage terms](https://rose1.ntu.edu.sg/dataset/actionRecognition/). Approval to download does not grant permission to redistribute raw clips or a derived dataset. All media stay in ignored local directories."]
    (root / "reports/ntu_authorized_pilot.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"status": "PASS", "samples": len(results), "range_bytes": ranged.transferred,
                      "original_rgb_bytes": report["disk"]["original_rgb_bytes"]}))


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        # Requests exception strings can include authenticated URLs; redact them.
        raise SystemExit(f"Official portal transport failure: {type(error).__name__}") from None
