# Third-party robot assets

Files under `assets/vendor/Isaac/Robots/Unitree/G1/` are downloaded unmodified from NVIDIA's public Isaac Sim 6.0 content server. The package authors created the environment geometry, task logic, composition layers, and previews, not the G1 model.

NVIDIA's [G1 asset catalog](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/assets/usd_assets_robots_humanoid.html) identifies the G1 asset license as BSD-3. The [Unitree ROS robot repository](https://github.com/unitreerobotics/unitree_ros) supplies the associated BSD 3-Clause notice, retained in `assets/vendor/LICENSE.unitree`. Consult the original vendor sources for asset-specific terms.

`assets/vendor/provenance.json` records downloaded URLs and SHA-256 hashes. Optional sensor, backpack and Inspire hand variants are not included. Isaac Sim's built-in material modules such as `OmniPBR.mdl` are referenced but are not redistributed here.
