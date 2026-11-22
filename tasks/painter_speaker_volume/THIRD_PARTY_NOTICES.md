# Asset and helper provenance

- The Unitree G1 is referenced from the repository's existing vendored Isaac
  asset under `tasks/shared_desk/assets/vendor/Isaac/Robots/Unitree/G1/`. Its existing
  `tasks/shared_desk/assets/vendor/LICENSE.unitree` and provenance record apply.
- Physics-fixture authoring, G1 composition, numerical kinematics, joint targets
  and native contact readers reuse the repository's
  `tasks/portrait_shutter_timing/_support/` modules. Those files are unchanged.
- The room, painter, construction supplies, speaker enclosure, controls and
  display are task-local procedural geometry in `scene.py`; no new external
  meshes, textures, audio recordings or generated image assets are required.
- Isaac Sim is a separately installed NVIDIA runtime and is not redistributed
  in this package. The optional `imageio-ffmpeg` package supplies a video encoder
  in the runtime environment; its binary is not committed to this repository.
