"""Single source of truth for the benchmark's task packages."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TaskEntry:
    number: int
    key: str
    folder: str
    title: str
    aliases: tuple = ()
    layout_id: int = 0  # seeds the randomized layouts; fixed when the task joined, so renumbering keeps them

    @property
    def layout_seed(self):
        return self.layout_id or self.number

    @property
    def root(self):
        return REPO_ROOT / "tasks" / self.folder


# Release tasks keep current package identities and historical layout seed streams.
TASKS = (
    TaskEntry(1, 'desk', 'shared_desk', 'Shared desk'),
    TaskEntry(2, 'glass', 'glass_organization', 'Glass organization'),
    TaskEntry(3, 'lift', 'lift_table', 'Lift table', ('table',)),
    TaskEntry(4, 'travel', 'travel_packing', 'Travel packing', ('packing',)),
    TaskEntry(5, 'coffee', 'coffee_station', 'Coffee station'),
    TaskEntry(6, 'kitchen', 'kitchen_organization', 'Kitchen organization'),
    TaskEntry(7, 'shoes', 'shoe_storage', 'Shoe storage'),
    TaskEntry(8, 'laundry', 'laundry_organization', 'Laundry organization'),
    TaskEntry(9, 'dining', 'dining_table', 'Dining table'),
    TaskEntry(10, 'bedside', 'bedside_table', 'Bedside table'),
    TaskEntry(11, 'handover', 'mug_handover', 'Mug handover'),
    TaskEntry(12, 'living', 'living_room', 'Living room'),
    TaskEntry(13, 'book_organization', 'book_organization', 'Book Organization'),
    TaskEntry(14, 'whiteboard_reset', 'whiteboard_reset', 'Personalized Whiteboard Reset', layout_id=135),
    TaskEntry(15, 'containers', 'container_stacking', 'Container stacking', ('container', 'stacking'), layout_id=33),
    TaskEntry(16, 'organizer', 'drawer_organizer', 'Drawer organizer', layout_id=34),
    TaskEntry(17, 'breakfast_preparation', 'breakfast_preparation', 'Breakfast Preparation', layout_id=17),
    TaskEntry(18, 'beverage', 'beverage_selection', 'Beverage selection'),
    TaskEntry(19, 'product_photography', 'product_photography', 'Product Photography', layout_id=19),
    TaskEntry(20, 'supply', 'supply_rack', 'Supply rack arrangement'),
    TaskEntry(21, 'medication', 'medication_prep', 'Medication preparation'),
    TaskEntry(22, 'xylophone_performance', 'xylophone_performance', 'Xylophone Performance', layout_id=22),
    TaskEntry(23, 'walking_companion', 'walking_companion', 'Walking Companion'),
    TaskEntry(24, 'tree_drawing', 'tree_drawing', 'Tree Drawing', layout_id=24),
    TaskEntry(25, 'document_camera_setup', 'document_camera_setup', 'Document Camera Work Surface', layout_id=102),
    TaskEntry(26, 'tray', 'serving_tray_loading', 'Serving tray loading', ('serving',), layout_id=35),
    TaskEntry(27, 'object_inspection', 'object_inspection', 'Object Inspection', layout_id=27),
    TaskEntry(28, 'part_retrieval', 'part_retrieval', 'Part Retrieval', layout_id=28),
    TaskEntry(29, 'fan_adjustment', 'fan_adjustment', 'Fan Adjustment'),
    TaskEntry(30, 'socket_set_preparation', 'socket_set_preparation', 'Personalized Socket Set Preparation', layout_id=107),
    TaskEntry(31, 'object_search', 'object_search', 'Object Search'),
    TaskEntry(32, 'greeting', 'greeting', 'Personalized Greeting'),
    TaskEntry(33, 'drill_press_setup', 'drill_press_setup', 'Personalized Drill Press Setup', layout_id=105),
    TaskEntry(34, 'inspection_turntable_setup', 'inspection_turntable_setup', 'Personalized Inspection Turntable Setup', layout_id=106),
    TaskEntry(35, 'door_assistance', 'door_assistance', 'Door Assistance', layout_id=35),
    TaskEntry(36, 'tool_handover', 'tool_handover', 'Tool Handover'),
    TaskEntry(37, 'ergonomic_part_delivery', 'ergonomic_part_delivery', 'Ergonomic Part Delivery'),
    TaskEntry(38, 'workstation_cleanup', 'workstation_cleanup', 'Workstation Cleanup', layout_id=38),
    TaskEntry(39, 'cnc_unloading', 'cnc_unloading', 'CNC Part Unloading'),
    TaskEntry(40, 'fridge_organization', 'fridge_organization', 'Fridge Organization'),
    TaskEntry(41, 'workout_setup', 'workout_setup', 'Home Workout Setup'),
    TaskEntry(42, 'car_key_placement', 'car_key_placement', 'Car Key Placement'),
    TaskEntry(43, 'bed_arrangement', 'bed_arrangement', 'Bed Arrangement'),
    TaskEntry(44, 'window_blind', 'window_blind', 'Window Blind Adjustment', layout_id=44),
    TaskEntry(45, 'pegboard', 'tool_pegboard_setup', 'Tool pegboard setup', ('toolboard',), layout_id=36),
    TaskEntry(46, 'wine', 'wine_bottle', 'Wine bottle storage', layout_id=13),
    TaskEntry(47, 'toys', 'toy_cleanup', 'Toy cleanup', layout_id=14),
    TaskEntry(48, 'plant', 'plant_placement', 'Plant placement', layout_id=15),
    TaskEntry(49, 'phone', 'phone_placement', 'Phone placement', layout_id=16),
    TaskEntry(50, 'lamp', 'lamp_dimmer', 'Lamp dimmer setting', layout_id=17),
    TaskEntry(51, 'stamp_press_operation', 'stamp_press_operation', 'Personalized Stamp Press Operation', layout_id=110),
    TaskEntry(52, 'drawer', 'drawer_selection', 'Drawer selection', layout_id=19),
    TaskEntry(53, 'tablet', 'tablet_stand', 'Tablet placement', layout_id=20),
    TaskEntry(54, 'speaker', 'speaker_facing', 'Speaker placement', layout_id=21),
    TaskEntry(55, 'magazine', 'magazine_placement', 'Magazine placement', layout_id=22),
    TaskEntry(56, 'laptop', 'laptop_lid', 'Laptop placement', layout_id=23),
    TaskEntry(57, 'plants', 'plant_arrangement', 'Plant arrangement', layout_id=24),
    TaskEntry(58, 'bathroom', 'bathroom_counter', 'Bathroom counter', layout_id=25),
    TaskEntry(59, 'mail', 'mail_sorting', 'Mail sorting', layout_id=26),
    TaskEntry(60, 'bottles', 'bottle_storage', 'Bottle storage', layout_id=27),
    TaskEntry(61, 'charging', 'charging_station', 'Charging station', layout_id=28),
    TaskEntry(62, 'entryway', 'entryway_tidy', 'Entryway tidying', layout_id=29),
    TaskEntry(63, 'dishes', 'dish_putaway', 'Dish storage', layout_id=30),
    TaskEntry(64, 'cleaning', 'cleaning_supplies', 'Cleaning supplies storage', layout_id=31),
    TaskEntry(65, 'reading', 'reading_corner', 'Reading corner', layout_id=32),
    TaskEntry(66, 'transfer', 'tabletop_transfer', 'Tabletop Transfer', layout_id=66),
    TaskEntry(67, 'transport', 'transport_orientation', 'Transport orientation'),
    TaskEntry(68, 'lifted', 'lifted_transfer', 'Lifted transfer'),
    TaskEntry(69, 'grasp', 'cup_grasp', 'Cup grasp'),
    TaskEntry(70, 'jars', 'jar_sorting', 'Jar sorting'),
    TaskEntry(71, 'waste', 'waste_sorting', 'Waste sorting'),
    TaskEntry(72, 'wash', 'laundry_sorting', 'Laundry sorting'),
    TaskEntry(73, 'safety', 'child_pet_safety', 'Child and pet safety storage'),
    TaskEntry(74, 'monitor', 'monitor_height', 'Monitor height'),
    TaskEntry(75, 'lunch', 'lunch_packing', 'Lunch packing'),
    TaskEntry(76, 'plates', 'dish_separation', 'Dish separation'),
    TaskEntry(77, 'cutting', 'cutting_station', 'Cutting station'),
    TaskEntry(78, 'pantry', 'pantry_loading', 'Pantry loading'),
    TaskEntry(79, 'tea', 'tea_service', 'Tea service'),
    TaskEntry(80, 'scent', 'scent_shelf', 'Bathroom shelf'),
    TaskEntry(81, 'figurines', 'figurine_display', 'Shelf display', layout_id=81),
    TaskEntry(82, 'masonry_workbench', 'masonry_workbench', 'Masonry Workbench Setup', layout_id=82),
    TaskEntry(83, 'marking_tool_preparation', 'marking_tool_preparation', 'Carpenter Marking Tool Preparation'),
    TaskEntry(84, 'hardhat_selection', 'hardhat_selection', 'Construction Worker Hardhat Selection'),
    TaskEntry(85, 'auxiliary_table', 'auxiliary_table', 'Woodworking Auxiliary Table Height', layout_id=85),
    TaskEntry(86, 'wrench_orientation', 'wrench_orientation', 'Maintenance Wrench Orientation', layout_id=86),
    TaskEntry(87, 'painter_speaker_volume', 'painter_speaker_volume', 'Painter Speaker Volume', layout_id=87),
    TaskEntry(88, 'table_clearing', 'table_clearing', 'Table Clearing Order', layout_id=88),
    TaskEntry(89, 'presentation_kit_preparation', 'presentation_kit_preparation', 'Presentation Tool Kit', layout_id=103),
    TaskEntry(90, 'approach_side', 'approach_side', 'Approach Side', layout_id=90),
    TaskEntry(91, 'cabinet_closing', 'cabinet_closing', 'Cabinet Closing'),
    TaskEntry(92, 'hallway_pickup', 'hallway_pickup', 'Shared-Hallway Pickup', layout_id=92),
    TaskEntry(93, 'stove_setup', 'stove_setup', 'Personalized Stove Setup', layout_id=93),
    TaskEntry(94, 'mug_storage', 'mug_storage', 'Personalized Mug Storage', layout_id=94),
    TaskEntry(95, 'mirror_adjustment', 'mirror_adjustment', 'Adjustable Vanity Mirror', layout_id=95),
    TaskEntry(96, 'curtain_positioning', 'curtain_positioning', 'Sliding Curtain Privacy', layout_id=96),
    TaskEntry(97, 'pet_feeding_setup', 'pet_feeding_setup', 'Pet Feeding Station'),
    TaskEntry(98, 'laundry_airer_setup', 'laundry_airer_setup', 'Folding Drying Rack', layout_id=98),
    TaskEntry(99, 'serving_cart_setup', 'serving_cart_setup', 'Serving Cart Arrangement', layout_id=99),
    TaskEntry(100, 'monitor_adjustment', 'monitor_adjustment', 'Articulated Monitor Viewing', layout_id=100),
)

# A screening job can try unregistered packages: PRB_TRIAL_TASKS names a JSON list of
# [number, key, folder, title]. Set in the environment, so worker processes see them too.
if os.environ.get("PRB_TRIAL_TASKS"):
    TASKS += tuple(TaskEntry(*row) for row in json.loads(Path(os.environ["PRB_TRIAL_TASKS"]).read_text()))


def resolve(name):
    """Accept a key, alias, task number, or folder name."""
    text = str(name).strip()
    for task in TASKS:
        if text in (task.key, task.folder, str(task.number), *task.aliases):
            return task
    raise KeyError(f"Unknown task {name!r}; use one of {[t.key for t in TASKS]} or a task number")


def all_tasks():
    return list(TASKS)


if __name__ == "__main__":
    import sys
    # Shell helper: `python3 -m persona_robot_bench.registry desk` prints the folder.
    print(resolve(sys.argv[1]).folder if len(sys.argv) > 1 else "\n".join(t.folder for t in TASKS))
