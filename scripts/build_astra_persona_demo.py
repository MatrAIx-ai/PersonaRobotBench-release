#!/usr/bin/env python3
r"""Publish independently verified Task 87 Astra A/B recordings without a GPU.

Run with the existing CPU media environment::

    .runtime/astra-client/bin/python scripts/build_astra_persona_demo.py \
      --case-a outputs/astra_persona_task87_A_final \
      --case-b outputs/astra_persona_task87_B_final

Both unmodified 15 s recordings must pass the independent native physics,
RGB-D, API, command replay and video audit. Only then are post-run PASS labels
added outside the captured camera panels. There is no model call or simulator
launch here. The output uses H.264 CRF 18, so camera content is preserved but
decoded output pixels are not claimed to be bit-identical after compression.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VIDEO_NAME = "task87_astra_persona_ab_30s.mp4"
TITLE_BOX = (0, 0, 1480, 66)  # Exclusive right/bottom; the right clock is retained.
STATUS_BOX = (24, 1026, 1896, 1058)
SIZE, FPS, CASE_FRAMES = (1920, 1080), 30, 450
BACKGROUND, PANEL = (13, 18, 26), (23, 31, 42)
FOREGROUND, MUTED = (240, 245, 250), (173, 188, 205)
ACCENTS = {"A": (103, 211, 190), "B": (255, 205, 127)}
PERSONAS = {
    "A": {"preference": "gentle music", "target": 30,
          "statement": "I prefer gentle music at a low listening volume of 30%."},
    "B": {"preference": "heavy metal", "target": 70,
          "statement": "I prefer heavy metal at a higher listening volume of 70%."},
}
SENSITIVE_KEYS = frozenset({
    "authorization", "api_key", "apikey", "access_token", "auth_token",
    "bearer_token", "refresh_token", "client_secret", "password",
    "base_url", "endpoint", "endpoint_url", "api_url", "api_base",
})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_file(base, relative):
    base = Path(base).resolve()
    path = base / relative
    require(not path.is_symlink() and path.is_file()
            and path.resolve().is_relative_to(base), f"Missing or unsafe evidence path: {relative}")
    return path


def check_private_fields(value, label):
    """Reject credential/config fields; never rewrite the exact API evidence."""
    if isinstance(value, dict):
        for key, item in value.items():
            require(str(key).lower() not in SENSITIVE_KEYS or item in (None, "", {}, []),
                    f"Private endpoint/credential field in {label}; publication stopped")
            check_private_fields(item, label)
    elif isinstance(value, list):
        for item in value:
            check_private_fields(item, label)


def attempt_disclosure(path=None):
    """Final evidence cannot establish how many preceding attempts took place."""
    result = {"status": "not_provided", "packaged_final_runs": {"A": 1, "B": 1},
              "prior_attempt_counts_and_tuning": "unknown"}
    if path is not None:
        path = Path(path).resolve()
        history = read_json(path)
        require(isinstance(history, dict) and history, "--attempt-disclosure must contain a JSON object")
        check_private_fields(history, "attempt disclosure")
        result = {"status": "operator_supplied", "packaged_final_runs": {"A": 1, "B": 1},
                  "history": history, "source_file_sha256": sha256(path),
                  "scope": "Operator-supplied history; the independent audit verifies the packaged final runs."}
    return result


@lru_cache(maxsize=16)
def font(size, bold=False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    alternatives = [Path("/usr/share/fonts/truetype/dejavu") / family,
                    Path("/usr/share/fonts/truetype/liberation") /
                    ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf")]
    for path in alternatives:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError("Install DejaVu Sans or Liberation Sans for reproducible media labels")


def fitted_text(draw, xy, text, *, size, width, fill=FOREGROUND, bold=False):
    for actual in range(size, 11, -1):
        selected = font(actual, bold)
        if draw.textlength(text, font=selected) <= width:
            draw.text(xy, text, fill=fill, font=selected)
            return actual
    raise ValueError("Publication label will not fit its reserved band")


def label_frame(frame, persona):
    """Replace two display bands; all camera pixels and right clock stay put."""
    require(frame.mode == "RGB" and frame.size == SIZE, "Expected 1920 x 1080 RGB composite")
    profile = PERSONAS[persona]
    result = frame.copy()
    result.paste(BACKGROUND, TITLE_BOX)
    result.paste(PANEL, STATUS_BOX)
    draw = ImageDraw.Draw(result)
    title = f"GPT-6 Astra | Persona {persona}: {profile['preference']} | 50% → {profile['target']}%"
    fitted_text(draw, (16, 16), title, size=31, width=TITLE_BOX[2] - 32)
    status = (f"POST-RUN: native PASS | opposite persona FAIL | "
              f"Persona {persona}: 50% → {profile['target']}% | Simulation time; API waits omitted")
    fitted_text(draw, (32, 1028), status, size=18, width=1840, fill=MUTED)
    return result


def load_cases(case_a, case_b):
    cases = []
    for persona, directory in (("A", case_a), ("B", case_b)):
        directory = Path(directory).resolve()
        report = read_json(safe_file(directory, "report.json"))
        require(report.get("status") == "ok" and report.get("success") is True,
                f"Persona {persona}: recording is incomplete or unsuccessful")
        require(report.get("task_id") == 87 and report.get("persona") == persona,
                f"Persona {persona}: expected the matching Task 87 recording")
        require(report.get("model") == "gpt-6-astra" and report.get("real_model_inference") is True,
                f"Persona {persona}: actual GPT-6 Astra inference required")
        native, runtime = report["evaluation"], report["runtime_checks"]
        require(native.get("success") is True and native.get("checks")
                and all(value is True for value in native["checks"].values()),
                f"Persona {persona}: native checks did not all pass")
        require(runtime and all(value is True for value in runtime.values()),
                f"Persona {persona}: runtime checks did not all pass")
        require(report["wrong_persona_evaluation"].get("success") is False,
                f"Persona {persona}: opposite preference must fail")
        metrics = native["metrics"]
        require(metrics["initial_volume_percent"] == 50
                and metrics["target_volume_percent"] == PERSONAS[persona]["target"]
                and metrics["final_volume_percent"] == PERSONAS[persona]["target"],
                f"Persona {persona}: expected the native 50 → {PERSONAS[persona]['target']} percent result")
        video = report["video"]
        require(video.get("resolution") == list(SIZE) and video.get("fps") == FPS
                and video.get("frame_count") == CASE_FRAMES and video.get("duration_s") == 15,
                f"Persona {persona}: a complete 15 s, 1080p30 recording is required")
        video_path = safe_file(directory, f"task87_astra_{persona}.mp4")
        require(sha256(video_path) == video.get("sha256"), f"Persona {persona}: source video hash mismatch")
        for relative, expected in report["source_sha256"].items():
            require(sha256(safe_file(ROOT, relative)) == expected,
                    f"Persona {persona}: recorded source changed: {relative}")
        cases.append({"persona": persona, "directory": directory, "report": report, "video": video_path})
    a, b = (case["report"] for case in cases)
    for name in ("initial_state", "initial_state_sha256", "source_sha256", "scene_sha256", "raw_instruction"):
        require(a[name] == b[name], f"A/B recordings differ in {name}")
    require(a["raw_instruction"] == "Adjust the speaker for me.", "Unexpected raw instruction")
    return cases


def find_ffmpeg(explicit=None):
    candidate = explicit
    if not candidate and (ROOT / ".runtime/video_tools.json").is_file():
        candidate = read_json(ROOT / ".runtime/video_tools.json").get("ffmpeg")
    candidate = candidate or shutil.which("ffmpeg")
    require(candidate and Path(candidate).is_file(), "Provide --ffmpeg or .runtime/video_tools.json")
    return str(Path(candidate).resolve())


def audit_inputs(cases, ffmpeg, interpreter):
    command = [str(interpreter), str(ROOT / "scripts/validate_astra_persona_demo.py"),
               *(str(case["directory"]) for case in cases), "--ffmpeg", ffmpeg]
    print("Running the independent physics, API, RGB-D, replay and video audit…", file=sys.stderr, flush=True)
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, cwd=ROOT)
    try:
        audit = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("Independent validator did not return JSON; check its CPU dependencies") from error
    if not (result.returncode == 0 and audit.get("passed") is True and audit.get("complete_ab_demo") is True):
        names = [item.get("check", "unknown") for item in audit.get("failures", [])]
        raise ValueError("Independent A/B validation failed: " + "; ".join(names))
    return audit


def video_info(path, expected_frames):
    import av
    with av.open(str(path)) as container:
        require(len(container.streams.video) == 1 and not container.streams.audio,
                f"Expected one video stream and no audio: {path.name}")
        stream = container.streams.video[0]
        stream.thread_count = 2
        require((stream.width, stream.height) == SIZE and stream.average_rate == FPS,
                f"Unexpected video geometry/rate: {path.name}")
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            require(frame.pts is not None and (frame.width, frame.height) == SIZE
                    and abs(float(frame.pts * stream.time_base) - index / FPS) < 1e-6,
                    f"Nonuniform or missing decoded frame: {path.name}, frame {index}")
            count += 1
        require(count == expected_frames, f"Unexpected decoded frame count: {path.name}, {count}")
        require(stream.duration is not None
                and abs(float(stream.duration * stream.time_base) - count / FPS) < 1e-6,
                f"Container duration differs from decoded frames: {path.name}")
        return {"resolution": list(SIZE), "fps": FPS, "decoded_frames": count,
                "duration_s": count / FPS, "codec": stream.codec_context.name,
                "pixel_format": stream.codec_context.format.name,
                "time_base": str(stream.time_base), "sha256": sha256(path),
                "bytes": Path(path).stat().st_size}


def build_video(cases, target, ffmpeg):
    import av
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", "-threads", "2", "-movflags", "+faststart", str(target)]
    with tempfile.TemporaryFile() as errors:
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for case in cases:
                print(f"Encoding persona {case['persona']} (15 s)…", file=sys.stderr, flush=True)
                with av.open(str(case["video"])) as container:
                    stream = container.streams.video[0]
                    stream.thread_count = 2
                    count = 0
                    for index, frame in enumerate(container.decode(stream)):
                        require((frame.width, frame.height) == SIZE and frame.pts is not None
                                and abs(float(frame.pts * stream.time_base) - index / FPS) < 1e-6,
                                "Source frame size or timing changed during publication")
                        labelled = label_frame(frame.to_image().convert("RGB"), case["persona"])
                        encoder.stdin.write(labelled.tobytes())
                        count += 1
                    require(count == CASE_FRAMES, "Source video is not exactly 450 frames")
            encoder.stdin.close()
            require(encoder.wait(timeout=120) == 0, "CPU video encoder failed")
        except BaseException:
            encoder.kill()
            encoder.wait()
            raise
    return video_info(target, 2 * CASE_FRAMES)


def poster_image(cases):
    """Layout native 640 x 480 final RGB frames at 1:1 scale, with exterior labels."""
    canvas = Image.new("RGB", (1920, 1040), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((56, 34), "PERSONAROBOTBENCH  /  TASK 87  /  PHYSICAL A/B DEMO",
              font=font(20, True), fill=ACCENTS["A"])
    draw.text((56, 74), "GPT-6 Astra: one request, two preferences", font=font(43, True), fill=FOREGROUND)
    draw.text((56, 138), 'Raw instruction: “Adjust the speaker for me.”', font=font(28), fill=MUTED)
    boxes = []
    for index, case in enumerate(cases):
        persona = case["persona"]
        profile, accent = PERSONAS[persona], ACCENTS[persona]
        x, y, width = 56 + index * 928, 202, 880
        draw.rounded_rectangle((x, y, x + width, 894), radius=20, fill=PANEL)
        draw.rounded_rectangle((x + 26, y + 22, x + 71, y + 67), radius=12, fill=accent)
        draw.text((x + 39, y + 26), persona, font=font(27, True), fill=BACKGROUND)
        draw.text((x + 91, y + 28), profile["preference"].title(), font=font(29, True), fill=FOREGROUND)
        fitted_text(draw, (x + 26, y + 86), profile["statement"], size=20, width=width - 52, fill=MUTED)
        image_path = safe_file(case["directory"], "final_robot_camera.png")
        with Image.open(image_path) as original:
            require(original.mode == "RGB" and original.size == (640, 480), "Expected native final 640 x 480 RGB")
            image = original.copy()
        image_xy = (x + (width - image.width) // 2, y + 132)
        canvas.paste(image, image_xy)
        box = [*image_xy, image_xy[0] + image.width, image_xy[1] + image.height]
        boxes.append({"persona": persona, "box_xyxy_exclusive": box, "source": "final_robot_camera.png",
                      "source_sha256": sha256(image_path), "scale": 1, "crop": False})
        draw.text((x + 27, 833), f"50% → {profile['target']}%", font=font(31, True), fill=accent)
        draw.text((x + 285, 846), f"Target / result: {profile['target']}%", font=font(20), fill=FOREGROUND)
        draw.text((x + 603, 846), "Native PASS", font=font(20, True), fill=accent)
    draw.text((56, 922), "Actual final robot-camera images  ·  Opposite persona: FAIL in both cases",
              font=font(23), fill=FOREGROUND)
    fitted_text(draw, (56, 965),
                "Astra visual decisions → RGB-D + IK → native G1 fingertip contact | Persona controls listening volume.",
                size=20, width=1808, fill=MUTED)
    return canvas, boxes


def evidence_files(cases):
    """Explicit allowlist: no worker logs, endpoint settings, caches or credentials."""
    entries = {}
    required = (
        "report.json", "trace.json.gz", "contact_events.json.gz", "robot_motion.npz",
        "camera_timing.jsonl", "initial_camera.json", "initial_depth_m.npy",
        "initial_robot_camera.png", "final_robot_camera.png", "initial.png", "final.png",
        "inputs/profile.json", "inputs/instruction.json",
    )
    for case in cases:
        persona, directory, report = case["persona"], case["directory"], case["report"]
        names = [*required, f"task87_astra_{persona}.mp4"]
        require(report["inference_call_count"] == len(report["inference_calls"]), "Incomplete inference evidence")
        for index in range(report["inference_call_count"]):
            names.extend(f"observations/{index:03d}/{name}" for name in
                         ("sensors.npz", "depth_m.npy", "camera.json", "robot_camera.png"))
            names.extend(f"exchange/{kind}_{index:03d}.json" for kind in ("request", "response"))
            names.extend(f"exchange/inference_{index:03d}/{name}" for name in
                         ("request.json", "response.json", "robot_camera.png"))
        for name in names:
            path = safe_file(directory, name)
            if path.suffix == ".json":
                check_private_fields(read_json(path), name)
            entries[f"runs/{persona}/{name}"] = path
    sources = set(cases[0]["report"]["source_sha256"])
    sources.update({"scripts/build_astra_persona_demo.py", "scripts/validate_astra_persona_demo.py"})
    for name in sorted(sources):
        entries["sources/" + name] = safe_file(ROOT, name)
    return entries


def inventory(entries):
    return {name: {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
            if isinstance(value, bytes) else {"sha256": sha256(value), "bytes": value.stat().st_size}
            for name, value in sorted(entries.items())}


def archive_evidence(target, entries):
    require(sum(item["bytes"] for item in inventory(entries).values()) < 250 * 1024 * 1024,
            "Evidence exceeds the 250 MiB publication cap")
    with target.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, source in sorted(entries.items()):
                require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                        "Unsafe archive member path")
                size = len(source) if isinstance(source, bytes) else source.stat().st_size
                header = tarfile.TarInfo(name)
                header.size, header.mode, header.mtime = size, 0o644, 0
                stream = io.BytesIO(source) if isinstance(source, bytes) else source.open("rb")
                with stream:
                    archive.addfile(header, stream)
    expected = inventory(entries)
    with tarfile.open(target, "r:gz") as archive:
        require(set(archive.getnames()) == set(expected), "Archive member inventory differs")
        for member in archive:
            require(member.isfile(), "Evidence archive contains non-file member")
            digest = hashlib.sha256()
            with archive.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            require(digest.hexdigest() == expected[member.name]["sha256"], "Archived evidence hash mismatch")
    return {"file": target.name, "sha256": sha256(target), "bytes": target.stat().st_size,
            "regular_file_count": len(expected), "all_members_hash_verified": True}


def case_summary(case):
    report = case["report"]
    return {"persona": case["persona"], "music_preference": PERSONAS[case["persona"]]["preference"],
            "raw_instruction": report["raw_instruction"], "personalized_instruction": report["instruction"],
            "initial_volume_percent": 50, "target_volume_percent": PERSONAS[case["persona"]]["target"],
            "final_volume_percent": report["evaluation"]["metrics"]["final_volume_percent"],
            "native_success": True, "native_checks": report["evaluation"]["checks"],
            "runtime_checks": report["runtime_checks"], "opposite_persona_success": False,
            "inference_call_count": report["inference_call_count"],
            "model_actions": [{key: call[key] for key in
                               ("response_id", "simulation_time_s", "action", "inference_latency_s", "api_attempts")}
                              for call in report["inference_calls"]],
            "native_metrics": report["evaluation"]["metrics"],
            "source_video_sha256": report["video"]["sha256"],
            "source_report_sha256": sha256(case["directory"] / "report.json")}


def git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else None


def git_worktree_dirty():
    result = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"],
                            cwd=ROOT, text=True, capture_output=True)
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def publish(args):
    # Fail before any destination writes or expensive encoding when evidence is incomplete.
    cases = load_cases(args.case_a, args.case_b)
    ffmpeg = find_ffmpeg(args.ffmpeg)
    output, validation = args.output.resolve(), args.validation.resolve()
    require(not output.exists() or not any(output.iterdir()),
            "Output directory is nonempty; use a new --output to preserve the existing publication")
    require(not validation.exists(), "Validation file already exists; select a new --validation path")
    require(not validation.is_relative_to(output), "--validation must be outside --output")
    audit = audit_inputs(cases, ffmpeg, args.validator_python)
    require(audit["validator_sha256"] == sha256(ROOT / "scripts/validate_astra_persona_demo.py"),
            "Independent validator changed during the audit")
    entries = evidence_files(cases)
    history = attempt_disclosure(args.attempt_disclosure)
    entries["validation/attempt_disclosure.json"] = (args.attempt_disclosure.resolve()
        if args.attempt_disclosure else json_bytes(history))
    original_inventory = inventory(entries)
    output.parent.mkdir(parents=True, exist_ok=True)
    validation.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".astra-persona-publish-", dir=output.parent) as temporary:
        staged = Path(temporary) / "assets"
        staged.mkdir()
        video = build_video(cases, staged / VIDEO_NAME, ffmpeg)
        poster, image_boxes = poster_image(cases)
        poster.save(staged / "poster.jpg", quality=95, subsampling=0, optimize=True)
        summary = {
            "schema_version": 1, "passed": True, "complete_ab_demo": True,
            "created_utc": datetime.now(timezone.utc).isoformat(), "task_id": 87, "model": "gpt-6-astra",
            "scope": "Successful physical volume adjustment in Isaac Sim; fixed-base G1, generic RGB-D press skill",
            "raw_instruction": cases[0]["report"]["raw_instruction"],
            "same_initial_state_sha256": cases[0]["report"]["initial_state_sha256"],
            "scene_sha256": cases[0]["report"]["scene_sha256"],
            "source_sha256": cases[0]["report"]["source_sha256"],
            "publisher_sha256": sha256(Path(__file__)), "git_revision_at_publication": git_revision(),
            "git_worktree_dirty": git_worktree_dirty(),
            "git_revision_role": "Base checkout; the actual workflow is identified by archived sources and SHA-256 hashes.",
            "attempt_disclosure": history,
            "cases": [case_summary(case) for case in cases],
            "video": {"file": VIDEO_NAME, **video, "case_order": ["A", "B"],
                      "case_start_s": {"A": 0, "B": 15}, "simulation_duration_per_case_s": 15,
                      "time_basis": "simulation time; API waits omitted",
                      "edits": {"title_box_xyxy_exclusive": list(TITLE_BOX),
                                "status_box_xyxy_exclusive": list(STATUS_BOX),
                                "status_interpretation": "post-run results, including on earlier frames",
                                "camera_pixels_before_encoding": "unchanged outside the two display bands",
                                "encoding": "libx264, CRF 18, yuv420p; ordinary lossy recompression",
                                "cropping": False, "frame_interpolation": False,
                                "time_scaling": False, "camera_replacement": False}},
            "poster": {"file": "poster.jpg", "sha256": sha256(staged / "poster.jpg"),
                       "resolution": list(poster.size), "camera_images": image_boxes,
                       "encoding": "JPEG quality 95, 4:4:4; exact camera RGB PNGs retained in evidence"},
            "independent_validation": audit,
            "limitations": ["The task changes volume, not music genre.",
                            "The camera model selects a pixel; a generic RGB-D/IK skill executes the physical press.",
                            "The G1 base is fixed. This does not demonstrate navigation or universal task success.",
                            "Operator-supplied attempt counts are disclosed separately from measured run evidence."],
        }
        audit_bytes = json_bytes(audit)
        (staged / "independent_validation.json").write_bytes(audit_bytes)
        entries["validation/independent_validation.json"] = audit_bytes
        entries["validation/publication_before_archive.json"] = json_bytes(summary)
        readme = """# Task 87 Astra persona A/B evidence

The two final recordings are byte-for-byte copies in runs/A and runs/B,
including the exact API request bodies/raw responses, submitted RGB, optical-Z
depth, camera calibration, dense native physics/contact histories and videos.
No endpoint settings, authorization headers, worker logs or credentials are
included. Reports retain original local path strings; the validator resolves
artifacts using their relative directory layout.

sources/ snapshots the recorded task, success criteria, controller and model
interface plus the independent validator and publisher. Match these files to
a PersonaRobotBench checkout before re-auditing. The vendored Unitree G1 USD
assets are dependencies of that checkout, not duplicated in this archive.
manifest.json lists the SHA-256 and size of every other archived member.

From the matching checkout, after extracting this archive to /path/to/evidence:

    .runtime/isaacsim-python scripts/validate_astra_persona_demo.py \\
      /path/to/evidence/runs/A /path/to/evidence/runs/B

The audit runs on CPU and does not launch SimulationApp or call a model.
The published 30 s video is A followed by B, with only the title and status
bands replaced outside camera content, then H.264 CRF 18 recompression.
Post-run PASS labels describe the independently verified completed runs;
they do not claim every earlier video frame already satisfies the task.

There is one final recording for each persona in this package. Prior attempt
counts and tuning history cannot be inferred from these final recordings.
See validation/attempt_disclosure.json for the operator-supplied disclosure,
if provided, or an explicit unknown-history record. Such history is distinct
from the independent audit of the retained final runs and their source hashes.
"""
        entries["README.md"] = readme.encode()
        entries["manifest.json"] = json_bytes({
            "schema_version": 1, "git_revision": summary["git_revision_at_publication"],
            "git_worktree_dirty": summary["git_worktree_dirty"], "git_revision_role": summary["git_revision_role"],
            "original_run_directories": {case["persona"]: str(case["directory"]) for case in cases},
            "attempt_disclosure": history, "files": inventory(entries),
            "excluded": ["worker/launch logs", "endpoint/credential settings", "caches", "vendored G1 asset copies"],
        })
        print("Packing and verifying the portable evidence archive…", file=sys.stderr, flush=True)
        summary["evidence"] = archive_evidence(staged / "evidence.tar.gz", entries)
        require(inventory({name: entries[name] for name in original_inventory}) == original_inventory,
                "Input/source files changed while publishing; no artifacts published")
        summary["input_evidence_unchanged_during_publication"] = True
        summary["publication_checks"] = {"independent_complete_ab_audit_passed": True,
                                         "all_900_output_frames_decoded": True,
                                         "output_30_seconds_1920x1080_30fps": True,
                                         "archive_members_hash_verified": True,
                                         "input_evidence_and_sources_unchanged": True}
        metadata = json_bytes(summary)
        (staged / "metadata.json").write_bytes(metadata)
        with tempfile.NamedTemporaryFile(prefix=".astra-validation-", dir=validation.parent, delete=False) as stream:
            validation_tmp = Path(stream.name)
            stream.write(metadata)
        try:
            if output.exists():
                output.rmdir()  # Only an empty, pre-existing destination is accepted.
            staged.replace(output)
            validation_tmp.replace(validation)
        finally:
            validation_tmp.unlink(missing_ok=True)
    return {"passed": True, "complete_ab_demo": True, "output": str(output),
            "validation": str(validation), "video": summary["video"],
            "evidence": summary["evidence"], "independent_checks": audit["passed_checks"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-a", type=Path, required=True)
    parser.add_argument("--case-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/astra_persona")
    parser.add_argument("--validation", type=Path, default=ROOT / "validation/astra_persona_demo.json")
    parser.add_argument("--ffmpeg", type=Path, help="CPU ffmpeg executable; otherwise .runtime/video_tools.json or PATH")
    parser.add_argument("--validator-python", type=Path, default=ROOT / ".runtime/isaacsim-python",
                        help="CPU Python launcher with NumPy, Pillow and SciPy for independent validation")
    parser.add_argument("--attempt-disclosure", type=Path,
                        help="Optional operator JSON describing prior probes/tuning; otherwise history is unknown")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(publish(args), indent=2, allow_nan=False))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"Publication stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
