# Third-party robot assets

This package has no robot files of its own. Its scenes reference the unmodified Unitree G1 copy in
`../shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/`, downloaded from NVIDIA's public Isaac Sim 6.0
content server; keep the repository together. The package authors created the environment geometry,
task logic, composition layers and previews, not the G1 model.

NVIDIA's [G1 asset catalog](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/assets/usd_assets_robots_humanoid.html)
identifies the G1 asset license as BSD-3. The [Unitree ROS robot repository](https://github.com/unitreerobotics/unitree_ros)
supplies the associated BSD 3-Clause notice, retained in `../shared_desk/assets/vendor/LICENSE.unitree`.
`../shared_desk/assets/vendor/provenance.json` records the downloaded URLs and SHA-256 hashes; the
offline validator checks them.
