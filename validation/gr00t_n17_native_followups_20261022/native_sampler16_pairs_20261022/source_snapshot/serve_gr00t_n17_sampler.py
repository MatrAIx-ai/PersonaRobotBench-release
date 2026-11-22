#!/usr/bin/env python3
"""Persistent official N1.7 inference on loopback; no simulator or reference policy."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path('/dev/shm/personarobotbench_gr00t_20261019/repo')
sys.path.insert(0, str(ROOT))
from persona_robot_bench.gr00t_n17.wire import atomic_json, pack_arrays, unpack_arrays  # noqa: E402 - allow direct execution from scripts/

from persona_robot_bench.gr00t_n17.identity import (  # noqa: E402
    CHECKPOINT_SHA256,
    CODE_REVISION,
    COSMOS_REVISION,
    MODEL_ID,
    MODEL_REVISION,
)

TAG = "real_g1_relative_eef_relative_joints"


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=5578)
    parser.add_argument("--denoising-steps", type=int, choices=(4,8,16,32), default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = {
        "status": "loading",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "code_revision": CODE_REVISION,
        "embodiment": TAG,
        "pid": os.getpid(),
        "hostname": os.uname().nodename,
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
    }
    atomic_json(args.out / "server_status.json", receipt)
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(args.code), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != CODE_REVISION:
            raise ValueError(f"GR00T code revision differs: {revision}")
        if subprocess.check_output(
            [
                "git",
                "-C",
                str(args.code),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            text=True,
        ).strip():
            raise ValueError("Official GR00T source has tracked modifications")
        config = json.loads((args.checkpoint / "processor_config.json").read_text())
        modalities = config["processor_kwargs"]["modality_configs"][TAG]
        stats = json.loads((args.checkpoint / "statistics.json").read_text())[TAG]
        receipt["modalities"] = modalities
        receipt["state_dims"] = {k: len(v["mean"]) for k, v in stats["state"].items()}
        receipt["action_dims"] = {k: len(v["mean"]) for k, v in stats["action"].items()}
        receipt["files_sha256"] = {
            p.name: file_hash(p) for p in sorted(args.checkpoint.glob("*.safetensors"))
        }
        for name in (
            "config.json",
            "processor_config.json",
            "statistics.json",
            "embodiment_id.json",
        ):
            receipt["files_sha256"][name] = file_hash(args.checkpoint / name)
        if receipt["files_sha256"] != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint files differ from pinned release hashes")
        sys.path.insert(0, str(args.code))
        import numpy as np
        import torch
        import transformers
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        started = time.monotonic()
        policy = Gr00tPolicy(
            model_path=str(args.checkpoint),
            embodiment_tag="REAL_G1",
            device="cuda:0",
            strict=True,
        )
        loaded_sampler_steps = int(policy.model.action_head.num_inference_timesteps)
        policy.model.action_head.num_inference_timesteps = args.denoising_steps
        receipt["loaded_default_denoising_steps"] = loaded_sampler_steps
        receipt["effective_denoising_steps"] = int(policy.model.action_head.num_inference_timesteps)
        receipt["sampler_override_scope"] = "Runtime ODE integration steps only, unchanged checkpoint weights and official SDK; same override as official open_loop_eval.py"
        receipt.update(
            status="ok",
            load_wall_s=time.monotonic() - started,
            versions={
                "python": sys.version,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
            },
            gpu_name=torch.cuda.get_device_name(0),
            cosmos_revision=getattr(
                policy.model.backbone.model.config, "_commit_hash", None
            ),
        )
        if receipt["cosmos_revision"] != COSMOS_REVISION:
            raise ValueError("Cosmos dependency revision differs from frozen release")
        atomic_json(args.out / "server_status.json", receipt)
        calls = 0

        class Handler(BaseHTTPRequestHandler):
            def respond(self, status, value):
                body = json.dumps(value, allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path not in ("/health", "/metadata"):
                    return self.respond(
                        404, {"status": "error", "error": "Unknown endpoint"}
                    )
                self.respond(200, {**receipt, "completed_inferences": calls})

            def do_POST(self):
                nonlocal calls
                try:
                    if self.path != "/infer":
                        return self.respond(
                            404, {"status": "error", "error": "Unknown endpoint"}
                        )
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= 16 * 1024 * 1024:
                        raise ValueError("Request size outside bounds")
                    data = json.loads(self.rfile.read(length))
                    arrays = unpack_arrays(data["arrays"])
                    expected = {
                        f"{g}.{k}"
                        for g in ("video", "state")
                        for k in modalities[g]["modality_keys"]
                    }
                    if set(arrays) != expected:
                        raise ValueError("Observation keys differ from checkpoint")
                    observation = {
                        g: {
                            k: arrays[f"{g}.{k}"]
                            for k in modalities[g]["modality_keys"]
                        }
                        for g in ("video", "state")
                    }
                    instruction = data["instruction"]
                    if not isinstance(instruction, str) or not instruction.strip():
                        raise ValueError("Nonempty personalized instruction required")
                    observation["language"] = {
                        modalities["language"]["modality_keys"][0]: [[instruction]]
                    }
                    seed = int(data["inference_seed"])
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    with torch.inference_mode():
                        actions, _ = policy.get_action(observation)
                    torch.cuda.synchronize()
                    latency = time.monotonic() - started
                    calls += 1
                    result = {
                        "status": "ok",
                        "request_id": data["request_id"],
                        "inference_seed": seed,
                        "actions": pack_arrays(actions),
                        "inference_wall_s": latency,
                        "server_call": calls,
                        "effective_denoising_steps": int(policy.model.action_head.num_inference_timesteps),
                        "model_revision": MODEL_REVISION,
                        "code_revision": CODE_REVISION,
                    }
                    with (args.out / "inferences.jsonl").open("a") as stream:
                        stream.write(
                            json.dumps(
                                {k: v for k, v in result.items() if k != "actions"}
                            )
                            + "\n"
                        )
                    self.respond(200, result)
                except Exception as error:
                    traceback.print_exc()
                    self.respond(
                        500,
                        {
                            "status": "error",
                            "error_type": type(error).__name__,
                            "error": str(error),
                        },
                    )

        print(json.dumps(receipt), flush=True)
        HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    except Exception as error:
        receipt.update(
            status="error",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        atomic_json(args.out / "server_status.json", receipt)
        raise


if __name__ == "__main__":
    main()
