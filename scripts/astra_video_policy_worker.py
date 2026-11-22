#!/usr/bin/env python3
"""Run real GPT-6 Astra vision decisions for an Isaac video file exchange.

The simulator writes request_000.json, request_001.json, ... atomically. Each
request names an RGB/proprioception NPZ, public actuator metadata JSON, a
personalized instruction and a response destination. This worker never loads a
scene, reads task goals, applies actions, or replaces failed calls with scripts.
Credentials come exclusively from the named environment variable.
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from persona_bridge.astra import (
    MODEL, AstraClient, AstraError, atomic_json, load_json, prepare_public_input,
)


def read_sensors(request):
    """Load only the explicitly allowed sensor arrays; ignore extra NPZ fields."""
    import numpy as np
    from PIL import Image

    with np.load(request["observation_npz"], allow_pickle=False) as observation:
        rgb = observation["rgb"]
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
            raise AstraError("Observation RGB must be nonempty uint8 HxWx3")
        raw_names = observation["joint_names"]
        if raw_names.ndim != 1 or raw_names.dtype.kind not in "US":
            raise AstraError("Observation joint_names must be a one-dimensional string array")
        names = raw_names.tolist()
        positions = observation["joint_positions_rad"]
        velocities = observation["joint_velocities_rad_s"]
        timestamps = observation["time_s"]
        if positions.shape != (1, len(names)) or velocities.shape != positions.shape or timestamps.shape != (1,):
            raise AstraError("NPZ joint state must have shape (1,N), time_s shape (1,)")
        measured = {"joint_names": names, "joint_positions_rad": positions[0].tolist(),
                    "joint_velocities_rad_s": velocities[0].tolist()}
        time_s = float(timestamps[0])
        png = io.BytesIO()
        Image.fromarray(rgb).save(png, format="PNG")
    metadata = load_json(Path(request["metadata_json"]).read_bytes())
    return measured, time_s, metadata, png.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange-dir", type=Path, required=True)
    parser.add_argument("--base-url", default=None, help="HTTPS API root; default OPENAI_BASE_URL or OpenAI v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Name of the environment variable containing the API key")
    parser.add_argument("--timeout", type=float, default=300.0, help="Maximum wait for the next simulator request")
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=2, help="Additional attempts for HTTP 429/5xx only (0..3)")
    args = parser.parse_args(argv)
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be finite and positive")
    exchange = args.exchange_dir.resolve()
    exchange.mkdir(parents=True, exist_ok=True)
    status_path = exchange / "worker_status.json"
    started = time.monotonic()
    completed = 0
    index = 0
    response_path = None
    request_id = None
    history = []

    def status(state, **details):
        atomic_json(status_path, {"schema_version": "1.0", "status": state, "model": MODEL,
                                  "worker_pid": os.getpid(), "completed_inferences": completed,
                                  "elapsed_wall_s": time.monotonic() - started, **details})
        print(f"Astra worker {state}; completed_inferences={completed}", flush=True)

    try:
        client = AstraClient(base_url=args.base_url, api_key_env=args.api_key_env,
                             timeout_s=args.api_timeout, max_retries=args.max_retries)
        atomic_json(exchange / "model_summary.json", {
            "schema_version": "1.0", "model": MODEL, "transport": "HTTPS Responses API",
            "reasoning_effort": "low", "structured_outputs": True,
            "policy_type": "vision_language_joint_target_decisions",
            "camera_input": "actual simulator robot-mounted RGB",
            "local_model_weights": False, "credential_storage": "environment only",
            "fixed_base": True, "locomotion_controller": False,
        })
        while True:
            response_path = None
            request_id = None
            request_path = exchange / f"request_{index:03d}.json"
            deadline = time.monotonic() + args.timeout
            status("waiting", request_index=index)
            while not request_path.is_file():
                if (exchange / "stop.json").is_file():
                    status("stopped")
                    return 0
                if time.monotonic() >= deadline:
                    raise AstraError("Timed out waiting for the next simulator request")
                time.sleep(0.1)
            if (exchange / "stop.json").is_file():
                status("stopped")
                return 0
            payload = load_json(request_path.read_bytes())
            if not isinstance(payload, dict) or payload.get("schema_version") != "1.0" or payload.get("status") != "ready":
                raise AstraError("Simulator request must have schema_version 1.0 and status ready")
            request_id = payload.get("request_id")
            if not isinstance(request_id, (str, int)) or isinstance(request_id, bool):
                raise AstraError("Simulator request_id must be a string or integer")
            response_path = Path(payload["response_path"]).resolve()
            if response_path.parent != exchange:
                raise AstraError("Response file must be inside the exchange directory")
            if response_path.exists():
                raise AstraError("Refusing to overwrite an existing policy response")
            measured, timestamp, metadata, png = read_sensors(payload)
            public = prepare_public_input(payload["instruction"], measured, metadata,
                                          time_s=timestamp,
                                          decision_horizon_s=payload.get("decision_horizon_s", 2.0),
                                          previous_actions=history)
            status("inferencing", request_index=index, request_id=request_id, simulation_time_s=timestamp)
            result = client.infer(public, png, artifact_dir=exchange / f"inference_{index:03d}")
            result.update({"schema_version": "1.0", "status": "ok", "request_id": request_id,
                           "simulation_time_s": timestamp, "request_index": index})
            atomic_json(response_path, result)
            history.append(result["action"])
            history = history[-3:]
            completed += 1
            index += 1
    except Exception as exc:
        # Class and sanitized contract/API error only: never serialize headers,
        # environment, endpoint credentials or a full traceback from urllib.
        message = str(exc) if isinstance(exc, AstraError) else "Worker failed while reading sensors or writing artifacts"
        failure = {"schema_version": "1.0", "status": "error", "model": MODEL,
                   "request_id": request_id, "error_type": type(exc).__name__, "error": message}
        atomic_json(exchange / "worker_error.json", failure)
        if response_path is not None and response_path.parent == exchange and not response_path.exists():
            atomic_json(response_path, failure)
        status("error", error=message)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
