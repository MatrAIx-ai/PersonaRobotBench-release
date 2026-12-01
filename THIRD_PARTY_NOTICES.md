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

## Visual 3D Models (`home_backgrounds/models/`)

Optional visual-only scene models in `home_backgrounds/models/` (paired with native task geometry/colliders via `tasks/*/config/visual_models.json` and `scripts/task_context_rooms.py`) come from:

- **Poly Haven** (`https://polyhaven.com/`, **CC0 1.0**): `ClassicNightstand_01`, `Drill_01`, `alarm_clock_01`, `all_purpose_cleaner`, `binder_notebook`, `bleach_bottle`, `book_encyclopedia_set_01`, `book_single_01`, `book_single_02`, `brass_goblets`, `brass_pan_01`, `cardboard_box_01`, `ceramic_vase_01`, `chinese_console_table`, `classic_laptop`, `cleaner_tin_01`, `combination_wrench`, `cross_pein_hammer`, `desk_lamp_arm_01`, `digital_wrist_watch`, `drain_cleaner`, `drawer_cabinet`, `fancy_picture_frame_01`, `food_apple_01`, `jug_01`, `long_life_food`, `lubricant_spray`, `mantel_clock_01`, `measuring_tape_01`, `medical_box`, `metal_jug`, `metal_office_desk`, `metal_toolbox`, `modern_arm_chair_01`, `modern_coffee_table_01`, `modern_wooden_cabinet`, `multi_cleaner_bottle`, `office_notepads`, `ornate_mirror_01`, `painted_wooden_cabinet`, `painted_wooden_chair_01`, `painted_wooden_table`, `planter_pot_clay`, `plastic_bottle_gallon`, `plastic_container`, `plastic_crate_01`, `plastic_crate_03`, `plastic_thermos`, `pliers`, `pot_enamel_01`, `potted_plant_01`, `ratchet_wrench`, `round_spectacles`, `screwdriver`, `side_table_01`, `side_table_tall_01`, `small_wooden_table_01`, `sofa_02`, `spray_paint_bottles`, `standing_picture_frame_01`, `steel_frame_shelves_01`, `steel_frame_shelves_02`, `throw_pillow_single`, `trowel_01`, `vintage_electric_kettle`, `wicker_basket_01`, `wicker_basket_02`, `wine_bottle_single`, `wooden_bowl_01`, `wooden_bowl_02`, `wooden_cutting_board`, `wooden_display_shelves_01`, `wooden_table_02`, `woodentable_01`.
- **Sketchfab (CC0 1.0)**: `ladle_b`, [Ladle](https://sketchfab.com/3d-models/ladle-33e751c2087542618e2e1a9d9ef77af8) by Virtual Museums of Małopolska.
- **Sketchfab** (**CC BY 4.0**, attribution preserved below and in per-task `config/visual_models.json`):
  - `banana_peel_c`: "15th - Fall // Banana Peel" by Ringo Gunther (`https://sketchfab.com/3d-models/15th-fall-banana-peel-60a3ba892429433d9b580998b1036c55`) — CC BY 4.0
  - `cap_a`: "Baseball Cap" by Scott VanArsdale (`https://sketchfab.com/3d-models/baseball-cap-1c1d34d73fd94e6b9e8f82b1eb7194a0`) — CC BY 4.0
  - `castle_toy_b`: "Castle Gate" by farooq.smurf (`https://sketchfab.com/3d-models/castle-gate-fecb08a7723e4fe5a7548f7bd73426f7`) — CC BY 4.0
  - `cereal_box_a`: "Dark Chocolate Cereal Box" by byamazaky (`https://sketchfab.com/3d-models/dark-chocolate-cereal-box-1f76a517808c493bb45ae92487dbf35c`) — CC BY 4.0
  - `charger_c`: "Nekteck 95W USB C Wall Charger" by doorbin (`https://sketchfab.com/3d-models/nekteck-95w-usb-c-wall-charger-0fdbc36cb64946b89cfe82baf770a0cd`) — CC BY 4.0
  - `chef_knife_a`: "CC0 - Kitchen Knife" by plaggy (`https://sketchfab.com/3d-models/cc0-kitchen-knife-9abb11c72259417682d790513ea5541f`) — CC BY 4.0
  - `chocolate_bar_c`: "Nestle Crunch Bar" by Yanez Designs (`https://sketchfab.com/3d-models/nestle-crunch-bar-4dbba75f5e0247b78ca6e35eb69eb6e3`) — CC BY 4.0
  - `cookie_c`: "chocolate cookies" by sv1nks (`https://sketchfab.com/3d-models/chocolate-cookies-19d25bd06e4440f58afec42f8cc40a26`) — CC BY 4.0
  - `dennis_posed_004`: "Dennis Posed 004 - Male Standing Business Model" by renderpeople (`https://sketchfab.com/3d-models/e211ffd52a96416e89c0cc415a388d61`) — CC BY 4.0
  - `dragon_figurine_a`: "Mythical Dragon Figurine" by Tyler Jackson (`https://sketchfab.com/3d-models/mythical-dragon-figurine-c548c7649ac84befa43c29d9daf1dba1`) — CC BY 4.0
  - `drinking_glass`: "Drinking Glass" by microsoft (`https://sketchfab.com/3d-models/09c765956e0d427485ead3469179b0ba`) — CC BY 4.0
  - `dumbbell_b`: "Dumbbell" by tadeus (`https://sketchfab.com/3d-models/dumbbell-2835f3bdc79a4e46aaf309cde977861c`) — CC BY 4.0
  - `eraser_c`: "Low-Poly 3D Model of Whiteboard Eraser" by fairuzkamil2 (`https://sketchfab.com/3d-models/low-poly-3d-model-of-whiteboard-eraser-b48f48c38d584a7d93067fbb846b9fde`) — CC BY 4.0
  - `eric_rigged_001_reach`, `eric_rigged_001_receive`, `eric_rigged_001_seated`, `eric_rigged_001_wave`: "Eric Rigged 001 - Rigged 3D Business Man" by renderpeople, posed per task (`https://sketchfab.com/3d-models/a46bc9f67aaa415bb4f3241eef900e7f`) — CC BY 4.0
  - `fork_metal`, `knife_metal`, `spoon_metal`: "Cutlery" by Niceums (`https://sketchfab.com/3d-models/67a28b6f421e4b65b522e1e4debcd6a8`) — CC BY 4.0
  - `frying_pan_b`: "Old frying pan" by Qwert Models (`https://sketchfab.com/3d-models/old-frying-pan-a976c9fadff94869919f4210b887586f`) — CC BY 4.0
  - `glasses_case_b`: "Glasses case from Poly by Google" by IronEqual (`https://sketchfab.com/3d-models/glasses-case-from-poly-by-google-106573d6efd94e65860699eca5f9a6c7`) — CC BY 4.0
  - `granola_bar_a`: "Granola Bar" by andrewfrueh (`https://sketchfab.com/3d-models/granola-bar-da29d9dc70354e9f9d1686db357a9779`) — CC BY 4.0
  - `key_fob_a`: "modern car key fob with three buttons" by ankit_072 (`https://sketchfab.com/3d-models/modern-car-key-fob-with-three-buttons-ba39170c1def4e90ad5d868fe4664f05`) — CC BY 4.0
  - `kitchen_counter_c`: "kitchen cabinet and counter" by fthylmaz (`https://sketchfab.com/3d-models/kitchen-cabinet-and-counter-329017048ba140d4b5700483a4c121a1`) — CC BY 4.0
  - `knight_figurine_a`: "Cartoon Knight Figurine" by Friendly Ninja 27 (`https://sketchfab.com/3d-models/cartoon-knight-figurine-47a57c0dfa3e4ce98fec0c1e82ea2083`) — CC BY 4.0
  - `lotion_bottle_b`: "moisturizing lotion bottle" by aegraphy (`https://sketchfab.com/3d-models/moisturizing-lotion-bottle-96aa00e885a7404cb8fc617368b5ffdf`) — CC BY 4.0
  - `metal_part_b`: "Casted Hard Surface Industrial Part" by Bayomy (`https://sketchfab.com/3d-models/casted-hard-surface-industrial-part-edb8b23859e84e87bc7beb365f0f12e0`) — CC BY 4.0
  - `monitor_c`: "Coumputer Monitor 24"" by thethieme (`https://sketchfab.com/3d-models/coumputer-monitor-24-3dfd70d1c9404b0997b0fb456a91fd02`) — CC BY 4.0
  - `mouse_a`: "Computer mouse." by kubassa (`https://sketchfab.com/3d-models/computer-mouse-4a6e2b1cf5d54ed5b97da093ed1e74a4`) — CC BY 4.0
  - `muffin_b`: "Chocolate Starbucks Muffin" by Jojo (`https://sketchfab.com/3d-models/chocolate-starbucks-muffin-8a50fbbe8d6040318caf69b25af7c7e6`) — CC BY 4.0
  - `mug_red`: "Classic Red Coffee Mug" by hungry_beagle (`https://sketchfab.com/3d-models/c89fa8b5390145488a28c41ec54ccc8d`) — CC BY 4.0
  - `pen_a`: "Luxury Pen" by dylanheyes (`https://sketchfab.com/3d-models/luxury-pen-11c3a825d8cd4c16ab2edc3f5613fd84`) — CC BY 4.0
  - `pencil_a`: "Low Poly Pencils" by BlackCube (`https://sketchfab.com/3d-models/low-poly-pencils-8905e50d59b949d68b3bd831c01bc5e5`) — CC BY 4.0
  - `pet_bed_b`: "Basic Cat Bed" by dojarico (`https://sketchfab.com/3d-models/basic-cat-bed-91957ec09a4e4fd5911ba1cec863e7b6`) — CC BY 4.0
  - `phone_c`: "Smartphone" by Naudaff3D (`https://sketchfab.com/3d-models/smartphone-793ce4333ddb4cb8ab30c6b1da96df81`) — CC BY 4.0
  - `pill_bottle_c`: "Medicine Bottle" by Wanna Be Thor (`https://sketchfab.com/3d-models/medicine-bottle-268e433a2ffd4f1eafd77b63009ef6f9`) — CC BY 4.0
  - `plate_ceramic_02`: "Ceramic Plate" by kusa192 (`https://sketchfab.com/3d-models/ec2aafa153214d2aa59d5860caeb8942`) — CC BY 4.0
  - `remote_a`: "Samsung TV Remote Control" by Tidominer (`https://sketchfab.com/3d-models/samsung-tv-remote-control-f1bbc61a42b94ee9a2976ca744f8962e`) — CC BY 4.0
  - `rug_b`: "Persian Tabriz Pictorial Carpet" by mfb64 (`https://sketchfab.com/3d-models/persian-tabriz-pictorial-carpet-0ce2fc1e54724cb79cbb08ab2182760a`) — CC BY 4.0
  - `ruler_b`: "Ruler" by IU Indianapolis University Library (`https://sketchfab.com/3d-models/ruler-db1883e2b2e04edfba72fa35751a7694`) — CC BY 4.0
  - `sandwich_c`: "Sandwich (hand-painted)" by adamaysils (`https://sketchfab.com/3d-models/sandwich-hand-painted-abbc30337667479b9897139d795c6018`) — CC BY 4.0
  - `serving_tray_a`: "Wood Tray" by Martin Ibbett (`https://sketchfab.com/3d-models/wood-tray-857eb67de4114e899789eb17de16711a`) — CC BY 4.0
  - `smartwatch_a`: "Smartwatch" by harrimyl (`https://sketchfab.com/3d-models/smartwatch-66972651bde34b05a3f4fc2a2465d2c2`) — CC BY 4.0
  - `snack_bag_a`: "Indian snacks - Balaji - Kurkure - Chips" by Flip (`https://sketchfab.com/3d-models/indian-snacks-balaji-kurkure-chips-a397a58700d74d27b0dccbfa7f6b8653`) — CC BY 4.0
  - `soap_bar_b`: "BAR OF SOAP" by Cécile Amstad (`https://sketchfab.com/3d-models/bar-of-soap-f573d3be48ca495999023e3b387f9f10`) — CC BY 4.0
  - `socket_a`: "Socket Head" by IU Indianapolis University Library (`https://sketchfab.com/3d-models/socket-head-4b379a171e12460eb6271bd1dba98612`) — CC BY 4.0
  - `soda_can_b`: "Simple Cola Can" by Blender3D (`https://sketchfab.com/3d-models/simple-cola-can-aaa11e57064848268d701a3586792d0d`) — CC BY 4.0
  - `spatula_a`: "Spatula (Spongebob)" by Yanez Designs (`https://sketchfab.com/3d-models/spatula-spongebob-c039015dad6245cabd9044c67ada4252`) — CC BY 4.0
  - `sunglasses_c`: "Aviator sunglasses" by Kimppo (`https://sketchfab.com/3d-models/aviator-sunglasses-00d1cb5aa82745228a3b764c97f867de`) — CC BY 4.0
  - `teapot_b`: "USSR Teapot" by Chernorot Bogdan (`https://sketchfab.com/3d-models/ussr-teapot-897bfbb49cea4457973d7e837e91cd4f`) — CC BY 4.0
  - `toast_a`: "Toasted Bread Slice 3D Model" by Ati (`https://sketchfab.com/3d-models/toasted-bread-slice-3d-model-fcb9a1617b8d45ffb88c1b0a1ffa7d9c`) — CC BY 4.0
  - `towel_b`: "Folded Towel Set" by paikfest (`https://sketchfab.com/3d-models/folded-towel-set-e19a76c4c94a4412be6e858fa8e14716`) — CC BY 4.0
  - `wizard_figurine_a`: "Mythical Wizard Figurine" by Tyler Jackson (`https://sketchfab.com/3d-models/mythical-wizard-figurine-9585f139b8974693b752b56530e82a43`) — CC BY 4.0
  - `worker_safety`: "Construction Worker In Safety Gear" by restore50 (`https://sketchfab.com/3d-models/f3d6999edb1e4cd99da2519c4d75bf2b`) — CC BY 4.0
  - `worker_training`: "Construction Worker in Training" by restore50 (`https://sketchfab.com/3d-models/428d8fc1ddff4e6facdd8c60bf90f246`) — CC BY 4.0
