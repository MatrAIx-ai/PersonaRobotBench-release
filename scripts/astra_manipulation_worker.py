#!/usr/bin/env python3
"""Request real GPT-6 Astra image-grounded bottle pick/place decisions.

The worker reads sequential request_NNN.json messages containing real camera
RGB and measured joints. It has no scene, fixture, evaluator or task adapter.
Each request supplies available_skills; previous_skill_status describes execution,
not task success. Model decisions are saved but never executed by this process.
"""

from __future__ import annotations

import argparse
import io
import math
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from persona_bridge.astra import MODEL, AstraError, atomic_json, load_json
from persona_bridge.astra_manipulation import (
    MANIPULATION_SKILLS, SKILL_STATUSES, AstraManipulationClient, prepare_manipulation_input,
)


def read_manipulation_sensors(payload):
    """Extra NPZ fields, including any depth/segmentation/state, are not forwarded."""
    import numpy as np
    from PIL import Image

    with np.load(payload["observation_npz"], allow_pickle=False) as observation:
        rgb = observation["rgb"]
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
            raise AstraError("Observation RGB must be nonempty uint8 HxWx3")
        names = observation["joint_names"]
        if names.ndim != 1 or names.dtype.kind not in "US":
            raise AstraError("Observation joint_names must be a one-dimensional string array")
        positions = observation["joint_positions_rad"]
        velocities = observation["joint_velocities_rad_s"]
        timestamp = observation["time_s"]
        if positions.shape != (1, len(names)) or velocities.shape != positions.shape or timestamp.shape != (1,):
            raise AstraError("Joint state must have shape (1,N), time_s shape (1,)")
        if (positions.dtype.kind not in "fiu" or velocities.dtype.kind not in "fiu"
                or timestamp.dtype.kind not in "fiu"):
            raise AstraError("Measured joints and time must be numeric arrays, not booleans or text")
        measured = {"joint_names": names.tolist(), "joint_positions_rad": positions[0].tolist(),
                    "joint_velocities_rad_s": velocities[0].tolist()}
        image = io.BytesIO()
        Image.fromarray(rgb).save(image, format="PNG")
        return measured, float(timestamp[0]), int(rgb.shape[1]), int(rgb.shape[0]), image.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange-dir", type=Path, required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout", type=float, default=300.0, help="Wait for next simulator request")
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=0, help="Additional HTTP 429/5xx attempts, 0..3")
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    exchange = args.exchange_dir.resolve()
    exchange.mkdir(parents=True, exist_ok=True)
    started, index, completed = time.monotonic(), 0, 0
    history, response_path, request_id = [], None, None
    previous_timestamp, sensor_size = None, None

    def status(state, **extra):
        atomic_json(exchange / "worker_status.json", {
            "schema_version": "1.0", "status": state, "model": MODEL, "worker_pid": os.getpid(),
            "completed_inferences": completed, "elapsed_wall_s": time.monotonic() - started, **extra,
        })
        print(f"Astra manipulation worker {state}; completed_inferences={completed}", flush=True)

    try:
        client = AstraManipulationClient(base_url=args.base_url, api_key_env=args.api_key_env,
                                  timeout_s=args.api_timeout, max_retries=args.max_retries)
        atomic_json(exchange / "model_summary.json", {
            "schema_version": "1.0", "model": MODEL, "transport": "HTTPS Responses API",
            "reasoning_effort": "low", "structured_outputs": True,
            "policy_type": "vision_language_pixel_manipulation_decisions",
            "skills": list(MANIPULATION_SKILLS), "camera_input": "actual robot-mounted RGB",
            "credential_storage": "environment only", "local_model_weights": False,
        })
        while True:
            response_path, request_id = None, None
            next_request = exchange / f"request_{index:03d}.json"
            deadline = time.monotonic() + args.timeout
            status("waiting", request_index=index)
            while not next_request.is_file():
                if (exchange / "stop.json").is_file():
                    status("stopped")
                    return 0
                if time.monotonic() >= deadline:
                    raise AstraError("Timed out waiting for the next simulator request")
                time.sleep(0.1)
            if (exchange / "stop.json").is_file():
                status("stopped")
                return 0
            payload = load_json(next_request.read_bytes())
            if not isinstance(payload, dict) or payload.get("schema_version") != "1.0" or payload.get("status") != "ready":
                raise AstraError("Request requires schema_version 1.0 and status ready")
            request_id = payload.get("request_id")
            if not isinstance(request_id, (str, int)) or isinstance(request_id, bool):
                raise AstraError("request_id must be a string or integer")
            response_path = Path(payload["response_path"]).resolve()
            if response_path.parent != exchange or response_path.exists():
                raise AstraError("Response must be a new file inside the exchange directory")
            previous_status = payload.get("previous_skill_status", "issued")
            if not isinstance(previous_status, str) or previous_status not in SKILL_STATUSES:
                raise AstraError("Invalid previous_skill_status; only issued, executed, failed and rejected are allowed")
            if history:
                history[-1]["status"] = previous_status
            measured, timestamp, width, height, png = read_manipulation_sensors(payload)
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise AstraError("Decision observations require strictly increasing simulation times")
            if sensor_size is not None and (width, height) != sensor_size:
                raise AstraError("Image dimensions must remain constant within one worker episode")
            public = prepare_manipulation_input(payload["instruction"], measured, image_width=width, image_height=height,
                                         time_s=timestamp, available_skills=payload.get("available_skills"),
                                         previous_skills=history)
            status("inferencing", request_index=index, request_id=request_id, simulation_time_s=timestamp)
            result = client.infer(public, png, artifact_dir=exchange / f"inference_{index:03d}")
            result.update(schema_version="1.0", status="ok", request_id=request_id,
                          request_index=index, simulation_time_s=timestamp)
            atomic_json(response_path, result)
            previous_timestamp, sensor_size = timestamp, (width, height)
            history.append({**result["action"], "status": "issued"})
            history = history[-3:]
            index += 1
            completed += 1
    except Exception as exc:
        message = str(exc) if isinstance(exc, AstraError) else "Worker failed while reading sensors or writing artifacts"
        failure = {"schema_version": "1.0", "status": "error", "model": MODEL, "request_id": request_id,
                   "error_type": type(exc).__name__, "error": message}
        atomic_json(exchange / "worker_error.json", failure)
        if response_path is not None and response_path.parent == exchange and not response_path.exists():
            atomic_json(response_path, failure)
        status("error", error=message)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
