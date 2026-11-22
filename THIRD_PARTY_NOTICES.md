# Third-party assets

Each task bundles unmodified Unitree G1 USD assets downloaded from NVIDIA's Isaac Sim 6.0 public asset server. The original download URLs and SHA-256 hashes are preserved in that task's `assets/vendor/provenance.json`.

The associated Unitree BSD 3-Clause notice is retained as `assets/vendor/LICENSE.unitree` in each of:

- `tasks/shared_desk/`
- `tasks/coffee_station/`
- `tasks/shoe_storage/`
- `tasks/laundry_organization/`

Each task also retains its original `THIRD_PARTY_NOTICES.md`, with vendor source and asset catalog links. The task geometry, logic, composition layers, and CAD previews are distinct from the third-party robot model.

Isaac Sim itself is not included. Install it separately and review NVIDIA's license prompt. Built-in material modules such as `OmniPBR.mdl` are supplied by the Isaac Sim installation.

## GR00T inference workflow

The workflow uses NVIDIA's [Isaac-GR00T N1.6.1 source](https://github.com/NVIDIA/Isaac-GR00T/tree/5dc80c4afd726b34faad1d8f7e007a13b34e4c88) and the public [GR00T-N1.6-G1-PnPAppleToPlate checkpoint](https://huggingface.co/nvidia/GR00T-N1.6-G1-PnPAppleToPlate/tree/897d0313a190f46a2cccaeb34077752a0db4b0de). The upstream source checkout and model weights are installed separately and are not bundled here.

The GR00T-derived policy/model initialization portions of `scripts/probe_gr00t_inference.py` and `scripts/gr00t_memory_probe.py` retain the upstream [NVIDIA source license](licenses/Isaac-GR00T-N1.6.1.LICENSE), copied verbatim from the pinned source revision. Its terms apply to those portions; this notice does not relicense the benchmark's independent interfaces, simulator wrappers, task code, or assets.

The [source license](https://github.com/NVIDIA/Isaac-GR00T/blob/5dc80c4afd726b34faad1d8f7e007a13b34e4c88/LICENSE) and [checkpoint license](https://huggingface.co/nvidia/GR00T-N1.6-G1-PnPAppleToPlate/blob/897d0313a190f46a2cccaeb34077752a0db4b0de/LICENSE) are distinct NVIDIA license texts with their own use terms. Refer to each when installing or using its component. The demonstration video is rendered from the benchmark scene and real model-driven simulator motion; it contains no model weights or third-party training footage.
