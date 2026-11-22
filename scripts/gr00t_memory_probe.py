"""Optional phase loading for the pinned GR00T N1.6 inference probe.

This uses the original BF16 checkpoint, backbone, action head, processor and
denoising schedule. Checkpoint tensors stay in CPU safetensors mappings; only
one complete phase is copied to the execution device at a time. Restoring an
inactive phase rebinds those mapped tensors instead of copying CUDA weights to
anonymous CPU memory. Mapped pages still consume reclaimable host memory.

Importing this module does not import torch, load a model, or use a GPU.
"""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time


def _mapped_checkpoint(model_path):
    """Read a complete indexed checkpoint without materializing a CPU copy."""
    from safetensors import safe_open

    root = Path(model_path).resolve()
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Phased loading requires a safetensors weight-map index")
    by_shard = {}
    for name, shard in weight_map.items():
        if not isinstance(name, str) or not isinstance(shard, str):
            raise ValueError("Checkpoint weight-map keys and shard names must be strings")
        path = (root / shard).resolve()
        if path.parent != root or not path.is_file():
            raise ValueError(f"Complete checkpoint shard required: {shard}")
        by_shard.setdefault(path, []).append(name)
    tensors = {}
    for path, names in sorted(by_shard.items()):
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            available = set(shard.keys())
            if not set(names) <= available:
                raise ValueError(f"Checkpoint index does not match shard {path.name}")
            for name in names:
                # CPU get_tensor returns file-backed storage. Do not clone,
                # pin_memory(), or cast all these tensors on the host.
                tensors[name] = shard.get_tensor(name)
    return tensors


def _slots(module, attribute):
    """Include aliases and nonpersistent buffers, retaining their owning module."""
    slots = []
    for path, child in module.named_modules(remove_duplicate=False):
        for name, tensor in getattr(child, attribute).items():
            if tensor is not None:
                full_name = f"{path}.{name}" if path else name
                slots.append((full_name, child, name, tensor))
    return slots


class _PhaseExecutor:
    """Keep mapped CPU parameters and execute the original two model phases."""

    def __init__(self, model, *, device, dtype):
        import torch

        self.model = model
        self.device = torch.device(device)
        self.dtype = dtype
        self.lock = threading.Lock()
        self.active = None
        self.phases = {}
        for name in ("backbone", "action_head"):
            module = getattr(model, name)
            parameters = _slots(module, "_parameters")
            buffers = _slots(module, "_buffers")
            if not parameters or any(t.device.type != "cpu" for _, _, _, t in parameters + buffers):
                raise ValueError(f"Phase {name} must start with CPU parameters and real CPU buffers")
            self.phases[name] = (module, parameters, buffers)
        covered = {id(t) for _, parameters, _ in self.phases.values() for _, _, _, t in parameters}
        if covered != {id(t) for t in model.parameters()}:
            raise ValueError("Unsupported model parameters outside backbone and action_head")
        self.details = {
            "mode": "phased",
            "implementation": "safetensors_cpu_mmap_rebind_v1",
            "execution_device": str(self.device),
            "parameter_dtype_on_device": str(dtype),
            "checkpoint_weights_modified": False,
            "denoising_schedule_modified": False,
            "automatic_device_map_or_offload_hooks": False,
            "inactive_parameters": "Original file-backed CPU tensors; no CUDA-to-CPU weight copy",
            "host_memory_note": "CPU mmap pages are reclaimable, not zero-memory; CUDA transfers and activations still need memory",
            "buffer_handling": "Constructor/checkpoint CPU buffers retained and restored; original buffer dtype preserved",
            "phase_parameter_bytes": {
                name: sum(t.numel() * t.element_size() for t in {id(t): t for _, _, _, t in parameters}.values())
                for name, (_, parameters, _) in self.phases.items()
            },
            "active_phase": None,
            "calls": [],
        }

    def _synchronize(self):
        if self.device.type == "cuda":
            import torch
            torch.cuda.synchronize(self.device)

    def _release_cache(self):
        if self.device.type == "cuda":
            import torch
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    @contextmanager
    def _on_device(self, name):
        import torch

        if self.active is not None:
            raise RuntimeError("Only one GR00T phase may be on the execution device")
        module, parameters, buffers = self.phases[name]
        self.active = name
        self.details["active_phase"] = name
        try:
            aliases = {}
            for _, owner, key, original in parameters:
                if id(original) not in aliases:
                    aliases[id(original)] = torch.nn.Parameter(
                        original.to(device=self.device, dtype=self.dtype), requires_grad=False
                    )
                owner._parameters[key] = aliases[id(original)]
            # Release the temporary alias dictionary before the phase runs.
            del aliases
            aliases = {}
            for _, owner, key, original in buffers:
                if id(original) not in aliases:
                    aliases[id(original)] = original.to(device=self.device)
                owner._buffers[key] = aliases[id(original)]
            del aliases
            yield
            self._synchronize()
        finally:
            # An allocation failure can leave temporary aliases alive before
            # their normal deletion above. Drop those references as well.
            aliases = None
            # Rebind, never module.cpu(): the latter creates a new anonymous
            # host allocation for every active weight and can exhaust RAM.
            for _, owner, key, original in parameters:
                owner._parameters[key] = original
            for _, owner, key, original in buffers:
                owner._buffers[key] = original
            # Siglip's optional RoPE cache is an unregistered tensor attribute.
            # Rebuild it on the next forward instead of retaining GPU memory or
            # leaving a CPU cache that its next GPU call would reuse incorrectly.
            for child in module.modules():
                cached = getattr(child, "freqs_cis", None)
                if isinstance(cached, torch.Tensor) and cached.device.type == "cuda":
                    child.freqs_cis = None
            self.active = None
            self.details["active_phase"] = None
            self._release_cache()

    def get_action(self, inputs):
        import torch

        with self.lock, torch.inference_mode():
            record = {}
            started = time.perf_counter()
            with self._on_device("backbone"):
                # In this pinned architecture backbone is registered first.
                # Its active CUDA parameter makes the original prepare_input
                # device/dtype rule correct, despite the inactive CPU head.
                first = next(self.model.parameters())
                if first.device != self.device or first.dtype != self.dtype:
                    raise RuntimeError("GR00T prepare_input requires its first parameter in the active backbone")
                del first
                backbone_inputs, action_inputs = self.model.prepare_input(inputs)
                backbone_output = self.model.backbone(backbone_inputs)
                del backbone_inputs
            record["backbone_load_forward_release_s"] = time.perf_counter() - started
            started = time.perf_counter()
            with self._on_device("action_head"):
                # No accelerate forward hook is involved: this is the actual
                # official get_action, including all configured denoising steps.
                output = self.model.action_head.get_action(backbone_output, action_inputs)
            record["action_head_load_forward_release_s"] = time.perf_counter() - started
            self.details["calls"].append(record)
            return output


def load_phased_policy(model_path, device="cuda:0"):
    """Return the official policy with mmap-backed, sequential phase execution.

    The checkpoint must already be complete locally. This function runs model
    construction and loading; actual GPU phase transfers occur during get_action.
    """
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel, AutoProcessor
    from transformers.modeling_utils import no_init_weights
    import gr00t.model  # Register the pinned official model and processor.
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.policy import BasePolicy

    target = torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("Phased GR00T inference requires an explicit CUDA device such as cuda:0")
    path = Path(model_path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if config.model_type != "Gr00tN1d6":
        raise ValueError("This phase loader supports the audited Gr00tN1d6 architecture only")
    # Training-only promotion is immediately undone by the official policy's
    # final BF16 conversion. Avoid it when constructing the inference skeleton.
    config.backbone_trainable_params_fp32 = False
    weights = _mapped_checkpoint(path)
    # Match from_pretrained's no-init construction: every persistent tensor is
    # supplied by the checkpoint below, so random initialization is unnecessary
    # (and the pinned Siglip2 initializer references an undefined Siglip2Model).
    # Keep buffers on CPU: nonpersistent RoPE frequencies are computed by their
    # constructors and are absent from the checkpoint, so they must stay real.
    with no_init_weights(), init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(
            config, torch_dtype=torch.bfloat16,
            transformers_loading_kwargs={"trust_remote_code": True, "local_files_only": True},
        )
    # assign=True binds CPU mapped storage into the meta parameter skeleton;
    # default copy-based loading would not materialize meta parameters correctly.
    model.load_state_dict(weights, strict=True, assign=True)
    model.requires_grad_(False)
    model.eval()
    executor = _PhaseExecutor(model, device=target, dtype=torch.bfloat16)
    executor.details["constructor_training_fp32_promotion_disabled"] = True
    executor.details["constructor_weight_initialization_skipped"] = True
    executor.details["checkpoint_parameter_dtypes"] = dict(Counter(str(t.dtype) for t in weights.values()))
    executor.details["checkpoint_mapped_tensor_bytes"] = sum(t.numel() * t.element_size() for t in weights.values())
    # Parameters own their mapped storage after assignment; retaining the input
    # dictionary is unnecessary. The executor retains the CPU parameter objects.
    del weights
    model.get_action = executor.get_action

    class PhasedGr00tPolicy(Gr00tPolicy):
        def __init__(self):
            BasePolicy.__init__(self, strict=True)
            self.model = model
            self.memory_mode_details = executor.details
            self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
            self.processor.eval()
            self.embodiment_tag = EmbodimentTag.UNITREE_G1
            self.modality_configs = self.processor.get_modality_configs()[self.embodiment_tag.value]
            self.collate_fn = self.processor.collator
            language = self.modality_configs["language"]
            if len(language.modality_keys) != 1 or language.delta_indices != [0]:
                raise ValueError("Only one current instruction is supported")
            self.language_key = language.modality_keys[0]

    return PhasedGr00tPolicy()
