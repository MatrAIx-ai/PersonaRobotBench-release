# Task 4 — Personalized Traveling Assistant

<!-- furnished-preview:start -->
![Furnished initial scene — 4K Isaac Sim render](../../home_backgrounds/previews/4k/travel_packing_initial.jpg)

**Furnished scene, 3840 × 2160:** [Initial](../../home_backgrounds/previews/4k/travel_packing_initial.jpg) · [Persona A](../../home_backgrounds/previews/4k/travel_packing_A.jpg) · [Persona B](../../home_backgrounds/previews/4k/travel_packing_B.jpg).

[Capture provenance](../../home_backgrounds/previews/4k/manifest.json) · [All furnished scenes](../../home_backgrounds/previews/4k/index.html#travel_packing)

From the repository root: `bash open_task.sh --task 4 --home`.
Persona images show authored reference layouts, not robot execution.
<!-- furnished-preview:end -->

The shared instruction is **“Pack my bag.”** All six items begin on the same staging table for both users.

- User A prioritizes outfit variety: shirt, pants, and jacket.
- User B prioritizes everyday essentials: wallet, charger, and toiletries.

The open suitcase has a rounded shell, a hinged lid, zipper trim, a lined mesh pocket, carrying handles, and wheels supported on a luggage stand. Items are a T-shirt, jeans, a zip jacket, a stitched wallet, a wall charger with coiled USB cable, and an open toiletry kit containing a lotion pump, cosmetic bottle, and sunscreen tube.

![Scene rendered in Isaac Sim](previews/isaac_initial.png)

## Run

```bash
bash open_task.sh --task travel
bash open_task.sh --task travel --scene A
bash run_task.sh --task travel --persona B --mode simulate --steps 2400 --report outputs/travel_B.json
```

## Success

All three persona-required items must be horizontal, fully supported inside the open bag, and non-overlapping. The other three items must remain horizontal and supported on the staging table. Every object must be settled below the runtime velocity thresholds. Requiring nonselected items to remain outside prevents both personas from being satisfied by packing everything.

Clothing uses thin garment-shaped meshes with necklines, sleeves, trouser legs, collars, pockets, and seams. Garments still simulate as single rigid bodies with convex collision hulls; cloth deformation is not modeled. The toiletries are one rigid kit, and the suitcase stays open with a fixed lid. Zipper closure, bag capacity deformation, and weight optimization are not modeled. Reference layouts are direct placements, not successful manipulation trajectories.

The external policy receives exact object and joint state plus semantic categories. `plan_task.py` provides abstract oracle pick/place targets; a grasp and motion controller is still required.
