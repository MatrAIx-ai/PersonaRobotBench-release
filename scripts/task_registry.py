"""Release task names and public numbers 1–100; no simulator imports.

NEW_TASKS/FOLDERS retain the set covered by the historical runtime reports.
DOCUMENT_TASKS are the retained 'To be built' rows from the 2026-10-03 task table;
the original fastener Task 87 was retired, and its replacement has separate evidence.
they have separate offline validation and must not inherit those runtime claims.
"""
ORIGINAL_TASKS = [
    (1, "desk", "shared_desk"), (2, "glass", "glass_organization"),
    (3, "lift", "lift_table"), (4, "travel", "travel_packing"),
    (5, "coffee", "coffee_station"), (6, "kitchen", "kitchen_organization"),
    (7, "shoes", "shoe_storage"), (8, "laundry", "laundry_organization"),
    (9, "dining", "dining_table"), (10, "bedside", "bedside_table"),
    (11, "handover", "mug_handover"), (12, "living", "living_room"),
    (17, "breakfast", "breakfast_preparation"), (18, "beverage", "beverage_selection"),
    (19, "photography", "product_photography"), (22, "xylophone", "xylophone_performance"),
]
NEW_TASKS = [
    # (number, alias, folder)
    (46, "wine", "wine_bottle"), (47, "toys", "toy_cleanup"), (48, "plant", "plant_placement"),
    (49, "phone", "phone_placement"), (50, "lamp", "lamp_dimmer"),
    (52, "drawer", "drawer_selection"), (53, "tablet", "tablet_stand"), (54, "speaker", "speaker_facing"),
    (55, "magazine", "magazine_placement"), (56, "laptop", "laptop_lid"), (57, "plants", "plant_arrangement"),
    (58, "bathroom", "bathroom_counter"), (59, "mail", "mail_sorting"), (60, "bottles", "bottle_storage"),
    (61, "charging", "charging_station"), (62, "entryway", "entryway_tidy"), (63, "dishes", "dish_putaway"),
    (64, "cleaning", "cleaning_supplies"), (65, "reading", "reading_corner"),
    (15, "containers", "container_stacking"), (16, "organizer", "drawer_organizer"),
    (26, "tray", "serving_tray_loading"),
    (45, "pegboard", "tool_pegboard_setup"),
    (70, "jars", "jar_sorting"),
    (71, "waste", "waste_sorting"),
    (72, "wash", "laundry_sorting"),
    (73, "safety", "child_pet_safety"),
    (74, "monitor", "monitor_height"),
    (75, "lunch", "lunch_packing"),
    (76, "plates", "dish_separation"),
    (77, "cutting", "cutting_station"),
    (78, "pantry", "pantry_loading"),
    (79, "tea", "tea_service"),
    (80, "scent", "scent_shelf"),
    (81, "figurines", "figurine_display"),
]
DOCUMENT_TASKS = [
    (13, "books", "book_organization"),
    (23, "walking", "walking_companion"), (24, "drawing", "tree_drawing"),
    (27, "inspection", "object_inspection"),
    (28, "retrieval", "part_retrieval"), (29, "fan", "fan_adjustment"),
    (31, "search", "object_search"),
    (32, "greeting", "greeting"),
    (35, "door", "door_assistance"),
    (36, "tool_handover", "tool_handover"), (37, "ergonomic", "ergonomic_part_delivery"),
    (38, "cleanup", "workstation_cleanup"), (39, "cnc", "cnc_unloading"),
    (40, "fridge", "fridge_organization"), (41, "workout", "workout_setup"),
    (42, "keys", "car_key_placement"), (43, "bed", "bed_arrangement"),
    (44, "blind", "window_blind"), (66, "transfer", "tabletop_transfer"),
    (67, "transport", "transport_orientation"), (68, "lifted", "lifted_transfer"),
    (69, "grasp", "cup_grasp"), (82, "masonry", "masonry_workbench"),
    (83, "marking", "marking_tool_preparation"), (84, "hardhat", "hardhat_selection"),
    (85, "auxiliary", "auxiliary_table"), (86, "wrench", "wrench_orientation"),
]
# Retained supplied designs 88–94 (Yixuan), built as task-kit packages. In 88,
# 90 and 91 every user wants the same final state; 92 preserves others' things: their
# persona checks need the trajectory recorded by scripts/process_task_isaac.py.
TASKS_88_94 = [
    (88, "clearing", "table_clearing"),
    (90, "approachside", "approach_side"), (91, "closing", "cabinet_closing"),
    (92, "hallway", "hallway_pickup"), (93, "stove", "stove_setup"), (94, "mugs", "mug_storage"),
]
# These new designs extend the supplied 1–94 catalog. Source designs without
# local packages are recorded in docs/task_catalog.json, not launchable.
EXPANSION_TASKS = [
    (95, "mirror_adjustment", "mirror_adjustment"),
    (96, "curtain_positioning", "curtain_positioning"),
    (97, "pet_feeding_setup", "pet_feeding_setup"),
    (98, "laundry_airer_setup", "laundry_airer_setup"),
    (99, "serving_cart_setup", "serving_cart_setup"),
    (100, "monitor_adjustment", "monitor_adjustment"),
]
BACKUP_EXPANSION_TASKS = [
    (101, "microphone_positioning", "microphone_positioning"),
    (104, "bench_vise_setup", "bench_vise_setup"),
]
# New source-document implementations retain their own physical evidence.
# Do not extend the historical document/expansion validation cohorts implicitly.
# Painter speaker volume moved from 108 to 87 when fastener sorting was retired.
IMPORTED_TASKS = [(20, "supply_rack", "supply_rack"), (21, "medication_prep", "medication_prep")]
CONTRIBUTED_TASKS = [(87, "painter_speaker_volume", "painter_speaker_volume")]
# Shared Google Doc tasks 121–130 (Qisen).
INTERACTION_TASKS = []
BACKUP_INTERACTION_TASKS = [(121, 'album_page_navigation', 'album_page_navigation'), (122, 'form_privacy_shield', 'form_privacy_shield'), (123, 'rook_strategy_move', 'rook_strategy_move'), (125, 'marble_run_routing', 'marble_run_routing'), (126, 'seed_sowing_pattern', 'seed_sowing_pattern'), (127, 'reusable_case_fastening', 'reusable_case_fastening'), (128, 'clockwork_winding', 'clockwork_winding'), (129, 'tabletop_bank_shot', 'tabletop_bank_shot'), (130, 'beam_balance_restoration', 'beam_balance_restoration')]
BACKUP_TASKS = sorted(BACKUP_EXPANSION_TASKS + BACKUP_INTERACTION_TASKS)
# These standalone packages were never in the public registry.
STANDALONE_BACKUP_TASKS = [
    (109, "guided_tile_assistance", "guided_tile_assistance"),
    (111, "portrait_shutter_timing", "portrait_shutter_timing"),
]


# Active task implementations assigned to the public task slots.
REPLACEMENT_TASKS = [
    (14, "whiteboard_reset", "whiteboard_reset"),
    (25, "document_camera_setup", "document_camera_setup"),
    (30, "socket_set_preparation", "socket_set_preparation"),
    (33, "drill_press_setup", "drill_press_setup"),
    (34, "inspection_turntable_setup", "inspection_turntable_setup"),
    (51, "stamp_press_operation", "stamp_press_operation"),
    (89, "presentation_kit_preparation", "presentation_kit_preparation"),
]
ALL_TASKS = sorted(REPLACEMENT_TASKS + IMPORTED_TASKS + INTERACTION_TASKS + ORIGINAL_TASKS + NEW_TASKS + DOCUMENT_TASKS + TASKS_88_94 + EXPANSION_TASKS + CONTRIBUTED_TASKS)
ALIASES = {alias: folder for _, alias, folder in ALL_TASKS}
ALIASES.update({"container": "container_stacking", "stacking": "container_stacking",
                "supply": "supply_rack", "medication": "medication_prep",
                "serving": "serving_tray_loading", "toolboard": "tool_pegboard_setup",
                "table": "lift_table", "packing": "travel_packing"})
NUMBERS = {str(number): alias for number, alias, _ in ALL_TASKS}
FOLDERS = [folder for _, _, folder in NEW_TASKS]


def resolve_task(value):
    """Resolve a public alias or document number without opening the simulator."""
    return ALIASES[NUMBERS.get(str(value), str(value))]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*ALIASES, *NUMBERS))
    print(resolve_task(parser.parse_args().task))
