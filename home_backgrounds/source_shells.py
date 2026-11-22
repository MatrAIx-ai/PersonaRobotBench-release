"""Physical room walls retained by the contextual visual overlays.

Use explicit paths: names such as Wall0 also occur on cups, pots and trays and
must never be mistaken for room scenery. These mappings change neither source
visibility nor collision geometry.
"""

SOURCE_REAR_WALLS = {
    "waste_sorting": ("/World/Counter/Wall",),
    "laundry_sorting": ("/World/LaundryRoom/BackWall",),
    "child_pet_safety": ("/World/Counter/Wall",),
    "lunch_packing": ("/World/Counter/Wall",),
    "dish_separation": ("/World/Counter/Wall",),
    "scent_shelf": ("/World/Vanity/Wall",),
    "table_clearing": ("/World/Counter/Wall",),
    "carrying_trips": ("/World/Counter/Wall",),
    "approach_side": ("/World/Walls/Front",),
    "cabinet_closing": ("/World/Counter/Wall",),
    "hallway_pickup": ("/World/Wall",),
    "stove_setup": ("/World/Counter/Wall",),
    "mug_storage": ("/World/Wall",),
}
SOURCE_ROOM_WALLS = {
    **SOURCE_REAR_WALLS,
    "approach_side": ("/World/Walls/Front", "/World/Walls/Back"),
}
