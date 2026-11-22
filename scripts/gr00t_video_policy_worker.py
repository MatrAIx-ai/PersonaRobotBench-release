#!/usr/bin/env python3
"""Persistent, offline GR00T N1.6 G1 inference for the local video recorder.

The recorder atomically publishes request_000.json, request_001.json, ... in
--exchange-dir. Each request uses the sensor schema from probe_task_inference:
schema_version, status, request_id, observation_npz, metadata_json, instruction,
and response_path. The worker validates real sensors, loads the local model once,
and writes one response and predicted_action_NNN.npz per request. A stop.json
file ends the worker between requests. No robot commands are applied here.

Model construction starts only after the first request has validated. Model
weights remain mapped on CPU between calls; the original backbone and action
head run on the GPU in separate phases. Isaac can remain loaded while waiting.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.gr00t_memory_probe import load_phased_policy
from scripts.probe_gr00t_inference import (
    CHECKPOINT_ID,
    CHECKPOINT_REVISION,
    GR00T_CODE_REVISION,
    file_sha256,
    memory_snapshot,
    prepare_observation,
    write_json,
)


ACTION_DIMENSIONS = {
    "left_arm": 7,
    "right_arm": 7,
    "left_hand": 7,
    "right_hand": 7,
    "waist": 3,
    "base_height_command": 1,
    "navigate_command": 3,
}


def runtime_versions(torch):
    import flash_attn
    import torchvision
    import transformers

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_build": torch.version.cuda,
        "transformers": transformers.__version__,
        "flash_attn": flash_attn.__version__,
        "cxx11_abi": torch.compiled_with_cxx11_abi(),
        "official_torch_pin_matches": torch.__version__.split("+")[0] == "2.7.1",
    }


def validate_action(action):
    """Validate the audited, decoded checkpoint output before recording it."""
    import numpy as np

    if not isinstance(action, dict) or set(action) != set(ACTION_DIMENSIONS):
        raise ValueError(f"Expected exactly the G1 action groups {list(ACTION_DIMENSIONS)}")
    statistics = {}
    for name, dimensions in ACTION_DIMENSIONS.items():
        value = action[name]
        if not isinstance(value, np.ndarray) or value.shape != (1, 30, dimensions):
            raise ValueError(f"Expected {name} action shape (1, 30, {dimensions})")
        if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
            raise ValueError(f"Model returned nonfloating or nonfinite {name} actions")
        statistics[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "min": float(value.min()),
            "max": float(value.max()),
            "first_step": value[0, 0].tolist(),
            "last_step": value[0, -1].tolist(),
        }
    return statistics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange-dir", type=Path, required=True)
    parser.add_argument("--gr00t-code", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=900.0,
                        help="Maximum wait in seconds for each next request (default: 900)")
    parser.add_argument("--allow-overview-as-ego", action="store_true",
                        help="Explicitly permit the camera distribution mismatch")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    exchange = args.exchange_dir.resolve()
    exchange.mkdir(parents=True, exist_ok=True)
    model_path = args.model_path.resolve()
    code_path = args.gr00t_code.resolve()
    sys.path.insert(0, str(code_path))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    status_path = exchange / "worker_status.json"
    summary_path = exchange / "model_summary.json"
    started = time.monotonic()
    torch = None
    policy = None
    model_summary = None
    request_index = 0
    request = None
    response_path = None
    result = None
    completed = 0

    def status(state, **details):
        message = {
            "schema_version": "1.0",
            "status": state,
            "worker_pid": os.getpid(),
            "request_index": request_index,
            "completed_inferences": completed,
            "model_loaded": policy is not None,
            "elapsed_wall_s": time.monotonic() - started,
            **details,
        }
        write_json(status_path, message)
        print(json.dumps(message, allow_nan=False), flush=True)

    try:
        revision = subprocess.check_output(
            ["git", "-C", str(code_path), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != GR00T_CODE_REVISION:
            raise ValueError(
                f"Expected audited GR00T revision {GR00T_CODE_REVISION}, got {revision}"
            )

        while True:
            request = None
            response_path = None
            result = None
            request_path = exchange / f"request_{request_index:03d}.json"
            status("waiting", request_path=str(request_path))
            deadline = time.monotonic() + args.timeout
            while not request_path.is_file():
                if (exchange / "stop.json").is_file():
                    status("stopped", reason="stop.json received")
                    return 0
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for {request_path}")
                time.sleep(0.1)
            if (exchange / "stop.json").is_file():
                status("stopped", reason="stop.json received")
                return 0

            # The recorder must rename requests atomically after writing all
            # sensor files. A partial/malformed request is an actionable error.
            request = json.loads(request_path.read_text())
            response_path = exchange / f"response_{request_index:03d}.json"
            result = {
                "schema_version": "1.0",
                "status": "starting",
                "request_id": request.get("request_id"),
                "request_index": request_index,
                "worker_pid": os.getpid(),
                "worker_applied_actions": False,
                "task_success_evaluated": False,
                "execution_responsibility": "The recorder owns robot actuation; this worker only predicts actions",
                "memory_before_request": memory_snapshot(torch),
            }
            if request.get("schema_version") != "1.0" or request.get("status") != "ready":
                raise ValueError("Expected a ready sensor request with schema_version=1.0")
            if not isinstance(request.get("request_id"), str) or not request["request_id"]:
                raise ValueError("Expected a nonempty request_id")
            if not isinstance(request.get("response_path"), str) or not request["response_path"]:
                raise ValueError("Expected a nonempty response_path")
            response_path = Path(request["response_path"]).resolve()
            if response_path.exists():
                raise FileExistsError(f"Refusing to replace an existing response: {response_path}")
            action_path = response_path.with_name(f"predicted_action_{request_index:03d}.npz")
            if action_path.exists():
                raise FileExistsError(f"Refusing to replace existing actions: {action_path}")
            prepared, provenance = prepare_observation(
                request, model_path, allow_overview_as_ego=args.allow_overview_as_ego
            )
            result["observation"] = provenance
            status("sensors_validated", request_id=request["request_id"])

            if policy is None:
                status("loading_model", request_id=request["request_id"])
                import numpy as np
                import torch as torch_module

                torch = torch_module
                torch.cuda.set_device("cuda:0")
                torch.cuda.reset_peak_memory_stats()
                versions = runtime_versions(torch)
                memory_before_model = memory_snapshot(torch)
                load_started = time.monotonic()
                policy = load_phased_policy(model_path, "cuda:0")
                torch.cuda.synchronize()
                load_latency = time.monotonic() - load_started
                dtype_counts = Counter()
                device_counts = Counter()
                for parameter in policy.model.parameters():
                    dtype_counts[str(parameter.dtype)] += parameter.numel()
                    device_counts[str(parameter.device)] += parameter.numel()
                del parameter
                model_summary = {
                    "schema_version": "1.0",
                    "status": "loaded",
                    "worker_pid": os.getpid(),
                    "model": {
                        "id": CHECKPOINT_ID,
                        "expected_revision": CHECKPOINT_REVISION,
                        "code_revision": revision,
                        "model_path": str(model_path),
                        "config_sha256": file_sha256(model_path / "config.json"),
                        "weight_index_sha256": file_sha256(model_path / "model.safetensors.index.json"),
                        "memory_mode": "phased",
                        "loader": "Experimental phase-by-phase original model with CPU mmap weights",
                        "parameter_count_by_dtype": dict(dtype_counts),
                        "parameter_count_by_device_after_load": dict(device_counts),
                        "memory_mode_details": policy.memory_mode_details,
                    },
                    "runtime_versions": versions,
                    "model_load_latency_s": load_latency,
                    "memory_before_model": memory_before_model,
                    "memory_after_model": memory_snapshot(torch),
                }
                write_json(summary_path, model_summary)
                status("ready", request_id=request["request_id"], model_load_latency_s=load_latency)

            result["runtime_versions"] = model_summary["runtime_versions"]
            result["model"] = model_summary["model"]
            result["model_load_latency_s"] = model_summary["model_load_latency_s"] if completed == 0 else 0.0
            result["model_reused"] = completed > 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            result["memory_before_inference"] = memory_snapshot(torch)
            status("inferring", request_id=request["request_id"])
            inference_started = time.monotonic()
            action, info = policy.get_action(prepared)
            torch.cuda.synchronize()
            result["inference_latency_s"] = time.monotonic() - inference_started
            result["action"] = validate_action(action)
            response_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_action = action_path.with_name(action_path.name + ".tmp")
            with temporary_action.open("wb") as handle:
                np.savez_compressed(handle, **action)
            temporary_action.replace(action_path)
            result.update({
                "status": "ok",
                "action_npz": str(action_path),
                "action_sha256": file_sha256(action_path),
                "memory_after_inference": memory_snapshot(torch),
                "phase_timings": dict(policy.memory_mode_details["calls"][-1]),
            })
            # The returned action has already passed through the official
            # processor's decoding. In particular, relative arm training
            # targets are decoded against measured state by that processor.
            result["action_decoding"] = "Official Gr00tPolicy.get_action and processor decode_action"
            del action, info, prepared, provenance
            gc.collect()
            torch.cuda.empty_cache()
            result["memory_after_cleanup"] = memory_snapshot(torch)
            completed += 1
            result["completed_inferences"] = completed
            model_summary["completed_inferences"] = completed
            model_summary["memory_after_latest_cleanup"] = result["memory_after_cleanup"]
            write_json(summary_path, model_summary)
            write_json(response_path, result)
            status("ready", request_id=request["request_id"], response_path=str(response_path),
                   inference_latency_s=result["inference_latency_s"])
            request_index += 1
    except Exception as error:
        failure = {
            **(result or {"schema_version": "1.0", "request_id": None,
                         "request_index": request_index, "worker_applied_actions": False}),
            "status": "error",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        try:
            failure["memory_at_error"] = memory_snapshot(torch)
        except Exception:
            pass
        # An error before the request can supply a response path is still
        # visible to the recorder through these fixed exchange paths.
        write_json(exchange / "worker_error.json", failure)
        if response_path is not None and not response_path.exists():
            write_json(response_path, failure)
        status("error", error_type=type(error).__name__, error=str(error),
               response_path=str(response_path) if response_path is not None else None)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
