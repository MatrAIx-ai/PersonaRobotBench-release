#!/usr/bin/env python3
"""One real GR00T N1.6.1 forward pass from a saved Isaac sensor request.

Run with the separate GR00T environment; this script never starts Isaac, fetches
weights, or applies predicted commands. The official policy's observation,
processor, inference and action decoding methods are retained. Its initializer
is adapted to load BF16 safetensors directly onto one GPU with low CPU memory.

Example (after the simulator has written sensor_ready.json)::

    .venv-gr00t/bin/python scripts/probe_gr00t_inference.py \
        --gr00t-code .runtime/Isaac-GR00T-N1.6.1 \
        --model-path .runtime/models/GR00T-N1.6-G1-PnPAppleToPlate \
        --request .runtime/probe/sensor_ready.json --allow-overview-as-ego

The last flag explicitly permits the benchmark's external overview camera as
the checkpoint's ego_view input, an observation distribution mismatch. Output
is a probe of real model inference, not task success or verified robot control.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


GR00T_CODE_REVISION = "5dc80c4afd726b34faad1d8f7e007a13b34e4c88"
CHECKPOINT_ID = "nvidia/GR00T-N1.6-G1-PnPAppleToPlate"
CHECKPOINT_REVISION = "897d0313a190f46a2cccaeb34077752a0db4b0de"
WBC_REVISION = "3966393ed7a37612af16c9b77e7aaed91231c407"
# Official WBC supplemental_info/g1/g1_supplemental_info.py joint groups,
# ordered as the Pinocchio model's group indices (robot_model.py:175-202).
# In particular, hand order is index, middle, thumb, not actuator bus order.
G1_STATE_JOINTS = {
    **{f"{side}_leg": [f"{side}_{name}_joint" for name in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"
    )] for side in ("left", "right")},
    "waist": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    **{f"{side}_arm": [f"{side}_{name}_joint" for name in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw"
    )] for side in ("left", "right")},
    **{f"{side}_hand": [f"{side}_hand_{name}_joint" for name in (
        "index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2"
    )] for side in ("left", "right")},
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def memory_snapshot(torch=None):
    result = {}
    for source, keys in (("/proc/meminfo", ("MemAvailable", "SwapFree")),
                         ("/proc/self/status", ("VmRSS", "VmHWM"))):
        for line in Path(source).read_text().splitlines():
            name, _, value = line.partition(":")
            if name in keys:
                result[name + "_kib"] = int(value.split()[0])
    if torch is not None and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result["cuda"] = {
            "free_bytes": free, "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
    return result


def checkpoint_modalities(model_path):
    config = json.loads((Path(model_path) / "processor_config.json").read_text())
    modalities = config["processor_kwargs"]["modality_configs"]["unitree_g1"]
    for group in ("video", "state", "language"):
        if modalities[group]["delta_indices"] != [0]:
            raise ValueError(f"This current-frame probe requires {group}.delta_indices=[0]")
    if modalities["video"]["modality_keys"] != ["ego_view"]:
        raise ValueError("Expected the N1.6 Unitree G1 ego_view camera")
    if set(modalities["state"]["modality_keys"]) != set(G1_STATE_JOINTS):
        raise ValueError("Checkpoint state groups differ from the audited N1.6 G1 mapping")
    stats = json.loads((Path(model_path) / "statistics.json").read_text())["unitree_g1"]["state"]
    for key, names in G1_STATE_JOINTS.items():
        if len(stats[key]["mean"]) != len(names):
            raise ValueError(f"Checkpoint state dimension differs for {key}")
    return modalities


def prepare_observation(request, model_path, *, allow_overview_as_ego):
    """Validate measured sensors and map by exact joint names; never fill gaps."""
    import numpy as np
    from persona_bridge.gr00t import Gr00tObservationAdapter

    metadata_path = Path(request["metadata_json"])
    metadata = json.loads(metadata_path.read_text())
    camera_view = metadata.get("camera_view", "external_overview")
    if camera_view != "head_approximate" and not allow_overview_as_ego:
        raise ValueError("Pass --allow-overview-as-ego to acknowledge this explicit camera alias")
    with np.load(request["observation_npz"], allow_pickle=False) as archive:
        names = archive["joint_names"].tolist()
        positions = archive["joint_positions_rad"]
        times = archive["time_s"]
        rgb = archive["rgb"] if "rgb" in archive else archive["rgb_history"][-1]
        if (positions.ndim != 2 or positions.dtype != np.float32
                or times.ndim != 1 or len(times) != len(positions) or not len(times)
                or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
            raise ValueError("Expected float32 measured joint history and increasing finite times")
        if (not isinstance(names, list) or positions.shape[1] != len(names)
                or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names)):
            raise ValueError("Measured joint_names must uniquely identify every joint column")
        if "rgb_history" in archive and len(archive["rgb_history"]) != len(times):
            raise ValueError("Image and joint histories must have matching timestamps")
        if "rgb_history" in archive and not np.array_equal(rgb, archive["rgb_history"][-1]):
            raise ValueError("The current image differs from the last measured image history entry")
        observation = {
            "time_s": float(times[-1]),
            "robot": {"joint_names": names, "joint_positions_rad": positions[-1].copy()},
            "cameras": {"captured_rgb": rgb.copy()},
        }
    modalities = checkpoint_modalities(model_path)
    instruction = request["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Request instruction must be a nonempty string")
    compiled = metadata.get("compiled_instruction")
    if not isinstance(compiled, dict):
        compiled = {
            "schema_version": "1.0", "status": "ready",
            "raw_instruction": metadata.get("raw_instruction") or instruction,
            "personalized_instruction": instruction,
        }
    if compiled.get("personalized_instruction") != instruction:
        raise ValueError("Request and compiled instructions disagree")
    # Only [0] is supported here, so no sampling period or historical frame is
    # used by this adapter. The positive dt is a required adapter API argument.
    adapter = Gr00tObservationAdapter(
        modalities, camera_map={"ego_view": "captured_rgb"}, state_map=G1_STATE_JOINTS,
        state_dims={k: len(v) for k, v in G1_STATE_JOINTS.items()}, sample_dt_s=1.0,
    )
    adapter.record(observation, timestamp_s=observation["time_s"])
    prepared = adapter.build(compiled)
    provenance = {
        "observation_sha256": file_sha256(request["observation_npz"]),
        "metadata_sha256": file_sha256(metadata_path),
        "source_time_s": observation["time_s"], "measured_history_length": len(times),
        "simulator_loaded_as_reported": request.get("simulator_loaded"),
        "simulator_pid_as_reported": request.get("simulator_pid"),
        "used_history_indices": [-1], "checkpoint_input_delta_indices": [0],
        "state_joint_names_in_checkpoint_order": G1_STATE_JOINTS,
        "state_source_indices": {k: [names.index(n) for n in v] for k, v in G1_STATE_JOINTS.items()},
        "missing_state_imputation": False,
        "camera_mapping": {"ego_view": {
            "source": "captured_rgb", "view": camera_view, "prim_path": metadata.get("camera_path"),
            "distribution_mismatch": ("G1 head attachment with approximate training-camera calibration"
                                      if camera_view == "head_approximate" else
                                      "External or custom camera substituted for training ego camera"),
            "image_statistics": {"shape": list(rgb.shape), "min": int(rgb.min()),
                                 "max": int(rgb.max()), "mean": float(rgb.mean()),
                                 "standard_deviation": float(rgb.std()),
                                 "nonzero_fraction": float(np.count_nonzero(rgb) / rgb.size)},
        }},
        "language": {"raw_instruction": compiled["raw_instruction"],
                     "personalized_instruction": instruction},
        "modality_config": modalities,
        "wbc_mapping_revision": WBC_REVISION,
    }
    return prepared, provenance


def load_policy(model_path, device):
    """Use the pinned official policy with one whole-GPU BF16 model allocation."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoProcessor
    import gr00t.model  # Registers the official model and processor classes.
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.policy import BasePolicy

    class LowMemoryGr00tPolicy(Gr00tPolicy):
        def __init__(self):
            BasePolicy.__init__(self, strict=True)
            config = AutoConfig.from_pretrained(Path(model_path), local_files_only=True)
            # This training flag casts selected constructor parameters to FP32.
            # Official inference subsequently casts the entire model to BF16;
            # disable that temporary promotion to reach the same inference
            # dtype without a larger GPU/host allocation during loading.
            config.backbone_trainable_params_fp32 = False
            self.model = AutoModel.from_pretrained(
                Path(model_path), config=config, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True, device_map={"": device},
                local_files_only=True, use_safetensors=True,
            ).eval()
            # Do not call model.to() or use automatic CPU offload: the official
            # model's get_action methods do not support arbitrary device maps.
            self.processor = AutoProcessor.from_pretrained(
                Path(model_path), local_files_only=True
            )
            self.processor.eval()
            self.embodiment_tag = EmbodimentTag.UNITREE_G1
            self.modality_configs = self.processor.get_modality_configs()[self.embodiment_tag.value]
            self.collate_fn = self.processor.collator
            language = self.modality_configs["language"]
            if len(language.modality_keys) != 1 or language.delta_indices != [0]:
                raise ValueError("Only one current instruction is supported")
            self.language_key = language.modality_keys[0]

    return LowMemoryGr00tPolicy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gr00t-code", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, help="Override response_path from the request")
    parser.add_argument("--wait-timeout", type=float, default=600.0)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    parser.add_argument("--memory-mode", choices=("whole", "phased"), default="whole")
    parser.add_argument("--allow-overview-as-ego", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Validate sensors without loading a model")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(args.gr00t_code.resolve()))
    # All model and backbone files must already be local. An inaccessible
    # repository is never substituted or contacted by this worker.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    response_path = args.response or args.request.with_name("response.json")
    result = {"schema_version": "1.0", "status": "starting", "request_id": None,
              "actions_applied_to_robot": False, "task_success_evaluated": False,
              "memory_before_import": memory_snapshot()}
    torch = None
    try:
        deadline = time.monotonic() + args.wait_timeout
        while not args.request.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {args.request}")
            time.sleep(0.25)
        request = json.loads(args.request.read_text())
        result["request_id"] = request.get("request_id")
        if request.get("schema_version") != "1.0" or request.get("status") != "ready":
            raise ValueError("Expected a ready sensor request with schema_version=1.0")
        if not isinstance(request.get("request_id"), str) or not request["request_id"]:
            raise ValueError("Expected a nonempty request_id")
        response_path = args.response or Path(request["response_path"])
        revision = subprocess.check_output(
            ["git", "-C", str(args.gr00t_code), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != GR00T_CODE_REVISION:
            raise ValueError(f"Expected audited GR00T revision {GR00T_CODE_REVISION}, got {revision}")
        prepared, provenance = prepare_observation(
            request, args.model_path, allow_overview_as_ego=args.allow_overview_as_ego
        )
        result.update({"status": "sensors_validated", "observation": provenance,
                       "model": {"id": CHECKPOINT_ID, "expected_revision": CHECKPOINT_REVISION,
                                 "code_revision": revision, "model_path": str(args.model_path.resolve()),
                                 "memory_mode": args.memory_mode,
                                 "config_sha256": file_sha256(args.model_path / "config.json")}})
        write_json(response_path.with_name("inference_progress.json"), result)
        if args.validate_only:
            result["status"] = "validated"
        else:
            import numpy as np
            import torch
            import torchvision
            import transformers
            import flash_attn
            result["runtime_versions"] = {
                "python": sys.version.split()[0], "torch": torch.__version__,
                "torchvision": torchvision.__version__, "cuda_build": torch.version.cuda,
                "transformers": transformers.__version__, "flash_attn": flash_attn.__version__,
                "cxx11_abi": torch.compiled_with_cxx11_abi(),
                "official_torch_pin_matches": torch.__version__.split("+")[0] == "2.7.1",
            }
            torch.cuda.set_device(args.device)
            torch.cuda.reset_peak_memory_stats()
            result["memory_before_model"] = memory_snapshot(torch)
            started = time.monotonic()
            if args.memory_mode == "phased":
                from scripts.gr00t_memory_probe import load_phased_policy
                policy = load_phased_policy(args.model_path, args.device)
                result["model"]["loader"] = "Experimental phase-by-phase original model with CPU mmap weights"
            else:
                policy = load_policy(args.model_path, args.device)
                result["model"]["loader"] = "BF16 safetensors, low_cpu_mem_usage, whole-GPU device_map"
                result["model"]["constructor_training_fp32_promotion_disabled"] = True
            torch.cuda.synchronize()
            result["model_load_latency_s"] = time.monotonic() - started
            result["memory_after_model"] = memory_snapshot(torch)
            dtype_counts = Counter()
            device_counts = Counter()
            for parameter in policy.model.parameters():
                dtype_counts[str(parameter.dtype)] += parameter.numel()
                device_counts[str(parameter.device)] += parameter.numel()
            result["model"]["parameter_count_by_dtype"] = dict(dtype_counts)
            result["model"]["parameter_count_by_device"] = dict(device_counts)
            if hasattr(policy, "memory_mode_details"):
                result["model"]["memory_mode_details"] = policy.memory_mode_details
            result["status"] = "model_loaded"
            write_json(response_path.with_name("inference_progress.json"), result)
            started = time.monotonic()
            action, _ = policy.get_action(prepared)
            torch.cuda.synchronize()
            result["inference_latency_s"] = time.monotonic() - started
            if hasattr(policy, "memory_mode_details"):
                result["model"]["memory_mode_details"] = policy.memory_mode_details
            if not action or any(not np.isfinite(v).all() for v in action.values()):
                raise ValueError("Model returned missing or nonfinite actions")
            action_path = response_path.with_name("predicted_action.npz")
            np.savez_compressed(action_path, **action)
            result.update({
                "status": "ok", "action_npz": str(action_path.resolve()),
                "action_sha256": file_sha256(action_path),
                "action": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                               "min": float(v.min()), "max": float(v.max()),
                               "first_step": v[0, 0].tolist()} for k, v in action.items()},
                "controller_limitation": "Actions require the checkpoint's matching GR00T WholeBodyControl stack; no commands were executed",
            })
        result["memory_final"] = memory_snapshot(torch)
        write_json(response_path, result)
        print(json.dumps({"status": result["status"], "response": str(response_path)}), flush=True)
        return 0
    except Exception as error:
        result.update({"status": "error", "error_type": type(error).__name__,
                       "error": str(error), "traceback": traceback.format_exc()})
        try:
            result["memory_at_error"] = memory_snapshot(torch)
        except Exception:
            pass
        write_json(response_path, result)
        print(json.dumps({"status": "error", "response": str(response_path),
                          "error": str(error)}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
