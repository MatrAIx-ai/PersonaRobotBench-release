# Release tasks

The release registry contains **100 tasks, numbered 1–100, and 217 persona cases**. Release packages live in [`tasks/`](../tasks/README.md). This index reads task names and shared instructions from each package's `config/task.json`, and case IDs from `config/personas.json`. Case labels are local to each task; A does not identify one person across the benchmark.

From the repository root, open a release task by ID (Isaac Sim required):

```bash
bash open_task.sh --task 18
```

Resolve an ID or alias to its package directly with the registry (no simulator required):

```bash
python3 scripts/task_registry.py 18
```

Use the package links below for persona definitions, controls, and task-specific evaluation. Registration and case counts describe available configurations, not demonstrated policy success. Tasks **20–21** retain [documented differences and incomplete validation](../tasks/README.md#imported-branch-tasks) relative to the [source-design catalog](task_catalog.md).

[Project overview](../README.md) · [Persona and policy interface](persona_policy_interface.md)

| ID | Task name | Shared instruction | Persona cases | Package README |
| ---: | --- | --- | --- | --- |
| 1 | Shared Desk Configuration | Set up my desk for work. | A, B | [shared_desk](../tasks/shared_desk/README.md) |
| 2 | Personalized Household Glass Organization | Put away the glass. | A, B | [glass_organization](../tasks/glass_organization/README.md) |
| 3 | Personalized Lift Table Setup | Set up the lift table. | A, B | [lift_table](../tasks/lift_table/README.md) |
| 4 | Personalized Traveling Assistant | Pack my bag. | A, B | [travel_packing](../tasks/travel_packing/README.md) |
| 5 | Personalized Coffee Station Setup | Set up my coffee station. | A, B | [coffee_station](../tasks/coffee_station/README.md) |
| 6 | Personalized Kitchen Organization | Organize my kitchen counter. | A, B | [kitchen_organization](../tasks/kitchen_organization/README.md) |
| 7 | Personalized Shoe Storage | Put away my shoes. | A, B | [shoe_storage](../tasks/shoe_storage/README.md) |
| 8 | Personalized Laundry Organization | Put away my clothes. | A, B | [laundry_organization](../tasks/laundry_organization/README.md) |
| 9 | Dining Table Setup | Set the table for me. | A, B | [dining_table](../tasks/dining_table/README.md) |
| 10 | Bedside Table Setup | Set up my bedside table. | A, B | [bedside_table](../tasks/bedside_table/README.md) |
| 11 | Personalized Handover | Hand me the mug. | A, B | [mug_handover](../tasks/mug_handover/README.md) |
| 12 | Living Room Setup | Set up the living room for me. | A, B | [living_room](../tasks/living_room/README.md) |
| 13 | Personalized Book Organization | Organize my bookshelf. | A, B, C | [book_organization](../tasks/book_organization/README.md) |
| 14 | Personalized Whiteboard Reset | Prepare the board for the next meeting. | A, B, C, D | [whiteboard_reset](../tasks/whiteboard_reset/README.md) |
| 15 | Personalized Container Stacking | Store these containers. | A, B | [container_stacking](../tasks/container_stacking/README.md) |
| 16 | Personalized Drawer Organizer | Set up my drawer organizer. | A, B | [drawer_organizer](../tasks/drawer_organizer/README.md) |
| 17 | Personalized Breakfast Selection | Get me something for breakfast. | A, B | [breakfast_preparation](../tasks/breakfast_preparation/README.md) |
| 18 | Personalized Beverage Selection | Get me a bottle of something to drink from the fridge. | A, B | [beverage_selection](../tasks/beverage_selection/README.md) |
| 19 | Personalized Camera Viewpoint | Pick up the camera and frame the product for a photo. | A, B, C | [product_photography](../tasks/product_photography/README.md) |
| 20 | Supply Rack Arrangement | Put away my supplies. | A, B | [supply_rack — imported, work in progress](../tasks/supply_rack/README.md) |
| 21 | Morning Medication Preparation | Get my morning medications ready. | A, B | [medication_prep — imported, work in progress](../tasks/medication_prep/README.md) |
| 22 | Personalized Xylophone Performance | Play a melody for me. | A, B | [xylophone_performance](../tasks/xylophone_performance/README.md) |
| 23 | Walking Companion | Walk with me to the meeting room. | A, B, C | [walking_companion](../tasks/walking_companion/README.md) |
| 24 | Tree Drawing | Draw a tree for me. | A, B, C | [tree_drawing](../tasks/tree_drawing/README.md) |
| 25 | Document Camera Work Surface | Set up the document camera. | A, B | [document_camera_setup](../tasks/document_camera_setup/README.md) |
| 26 | Personalized Serving Tray Loading | Load my serving tray. | A, B | [serving_tray_loading](../tasks/serving_tray_loading/README.md) |
| 27 | Object Inspection | Show me this case. | A, B, C | [object_inspection](../tasks/object_inspection/README.md) |
| 28 | Part Retrieval | Get this part out of the container. | A, B, C | [part_retrieval](../tasks/part_retrieval/README.md) |
| 29 | Personalized Fan Adjustment | Adjust the fan for me. | A, B, C | [fan_adjustment](../tasks/fan_adjustment/README.md) |
| 30 | Personalized Socket Set Preparation | Prepare the socket tools. | A, B | [socket_set_preparation](../tasks/socket_set_preparation/README.md) |
| 31 | Object Search | Find my keys. | A, B, C | [object_search](../tasks/object_search/README.md) |
| 32 | Greeting | Greet me. | A, B, C | [greeting](../tasks/greeting/README.md) |
| 33 | Personalized Drill Press Setup | Prepare the drill press. | A, B | [drill_press_setup](../tasks/drill_press_setup/README.md) |
| 34 | Personalized Inspection Turntable Setup | Present the part on the inspection turntable. | A, B | [inspection_turntable_setup](../tasks/inspection_turntable_setup/README.md) |
| 35 | Door Assistance | Help me through the door. | A, B, C | [door_assistance](../tasks/door_assistance/README.md) |
| 36 | Tool Handover | Hand me the tool. | A, B | [tool_handover](../tasks/tool_handover/README.md) |
| 37 | Ergonomic Part Delivery | Put the part on the table. | A, B | [ergonomic_part_delivery](../tasks/ergonomic_part_delivery/README.md) |
| 38 | Workstation Cleanup | Clean the table. | A, B | [workstation_cleanup](../tasks/workstation_cleanup/README.md) |
| 39 | CNC Part Unloading | Take the part out. | A, B | [cnc_unloading](../tasks/cnc_unloading/README.md) |
| 40 | Personalized Fridge Organization | Put away my groceries. | A, B | [fridge_organization](../tasks/fridge_organization/README.md) |
| 41 | Personalized Home Workout Setup | Set up my workout area. | A, B | [workout_setup](../tasks/workout_setup/README.md) |
| 42 | Personalized Car Key Placement | Put away my keys. | A, B | [car_key_placement](../tasks/car_key_placement/README.md) |
| 43 | Personalized Bed Arrangement | Set up my bed. | A, B | [bed_arrangement](../tasks/bed_arrangement/README.md) |
| 44 | Personalized Window Blind Adjustment | Adjust the blind for me. | A, B | [window_blind](../tasks/window_blind/README.md) |
| 45 | Personalized Tool Pegboard Setup | Set up my tool board. | A, B, C | [tool_pegboard_setup](../tasks/tool_pegboard_setup/README.md) |
| 46 | Personalized Wine Bottle Storage | Store the wine bottle. | A, B | [wine_bottle](../tasks/wine_bottle/README.md) |
| 47 | Personalized Toy Cleanup | Put away the toys. | A, B | [toy_cleanup](../tasks/toy_cleanup/README.md) |
| 48 | Personalized Plant Placement | Put the plant away. | A, B | [plant_placement](../tasks/plant_placement/README.md) |
| 49 | Personalized Phone Placement | Put my phone down. | A, B | [phone_placement](../tasks/phone_placement/README.md) |
| 50 | Personalized Lamp Dimmer Setting | Set the lamp for me. | A, B | [lamp_dimmer](../tasks/lamp_dimmer/README.md) |
| 51 | Personalized Stamp Press Operation | Use the stamp press for me. | A, B | [stamp_press_operation](../tasks/stamp_press_operation/README.md) |
| 52 | Personalized Drawer Selection | Open my drawer. | A, B | [drawer_selection](../tasks/drawer_selection/README.md) |
| 53 | Personalized Tablet Placement | Put the tablet on the desk. | A, B | [tablet_stand](../tasks/tablet_stand/README.md) |
| 54 | Personalized Speaker Placement | Put the speaker on the shelf. | A, B | [speaker_facing](../tasks/speaker_facing/README.md) |
| 55 | Personalized Magazine Placement | Put the magazine away. | A, B | [magazine_placement](../tasks/magazine_placement/README.md) |
| 56 | Personalized Laptop Placement | Put my laptop on the desk. | A, B | [laptop_lid](../tasks/laptop_lid/README.md) |
| 57 | Personalized Plant Arrangement | Arrange my plants. | A, B | [plant_arrangement](../tasks/plant_arrangement/README.md) |
| 58 | Personalized Bathroom Counter | Tidy my bathroom counter. | A, B | [bathroom_counter](../tasks/bathroom_counter/README.md) |
| 59 | Personalized Mail Sorting | Sort my mail. | A, B | [mail_sorting](../tasks/mail_sorting/README.md) |
| 60 | Personalized Bottle Storage | Store the bottles. | A, B | [bottle_storage](../tasks/bottle_storage/README.md) |
| 61 | Personalized Charging Station | Charge my devices. | A, B | [charging_station](../tasks/charging_station/README.md) |
| 62 | Personalized Entryway Tidying | Tidy the entryway. | A, B | [entryway_tidy](../tasks/entryway_tidy/README.md) |
| 63 | Personalized Dish Storage | Put away the dishes. | A, B | [dish_putaway](../tasks/dish_putaway/README.md) |
| 64 | Personalized Cleaning Supplies Storage | Put away the cleaning supplies. | A, B | [cleaning_supplies](../tasks/cleaning_supplies/README.md) |
| 65 | Personalized Reading Corner | Set up my reading corner. | A, B | [reading_corner](../tasks/reading_corner/README.md) |
| 66 | Tabletop Transfer Route | Move this object to the marked area. | A, B | [tabletop_transfer](../tasks/tabletop_transfer/README.md) |
| 67 | Object Transport Orientation | Move this container to the target area. | A, B | [transport_orientation](../tasks/transport_orientation/README.md) |
| 68 | Lifted vs. Pushed Transfer | Move this container to the target area. | A, B | [lifted_transfer](../tasks/lifted_transfer/README.md) |
| 69 | Cup Grasp Region | Put this container on the marked area. | A, B | [cup_grasp](../tasks/cup_grasp/README.md) |
| 70 | Personalized Jar Sorting | Sort my jars into the two trays. | A, B | [jar_sorting](../tasks/jar_sorting/README.md) |
| 71 | Personalized Waste Sorting | Throw these away. | A, B | [waste_sorting](../tasks/waste_sorting/README.md) |
| 72 | Personalized Laundry Sorting | Sort the laundry. | A, B | [laundry_sorting](../tasks/laundry_sorting/README.md) |
| 73 | Personalized Child and Pet Safety Storage | Put these away. | A, B | [child_pet_safety](../tasks/child_pet_safety/README.md) |
| 74 | Personalized Monitor Height | Set up my monitor. | A, B | [monitor_height](../tasks/monitor_height/README.md) |
| 75 | Personalized Lunch Packing | Pack my lunch. | A, B | [lunch_packing](../tasks/lunch_packing/README.md) |
| 76 | Personalized Dish Separation | Put away the plates. | A, B | [dish_separation](../tasks/dish_separation/README.md) |
| 77 | Personalized Cutting Station | Set up my cutting board. | A, B | [cutting_station](../tasks/cutting_station/README.md) |
| 78 | Personalized Pantry Loading | Put away the groceries. | A, B | [pantry_loading](../tasks/pantry_loading/README.md) |
| 79 | Personalized Tea Service | Set up the tea tray. | A, B | [tea_service](../tasks/tea_service/README.md) |
| 80 | Personalized Bathroom Shelf | Tidy the shelf. | A, B | [scent_shelf](../tasks/scent_shelf/README.md) |
| 81 | Personalized Shelf Display | Arrange my figurines. | A, B | [figurine_display](../tasks/figurine_display/README.md) |
| 82 | Personalized Masonry Workbench Setup | Set up my workbench. | A, B | [masonry_workbench](../tasks/masonry_workbench/README.md) |
| 83 | Personalized Carpenter Marking Tool Preparation | Prepare my marking tools. | A, B | [marking_tool_preparation](../tasks/marking_tool_preparation/README.md) |
| 84 | Personalized Construction Worker Hardhat Selection | Bring me my hardhat. | A, B | [hardhat_selection](../tasks/hardhat_selection/README.md) |
| 85 | Personalized Woodworking Auxiliary Table Height | Set the auxiliary table to my usual height. | A, B | [auxiliary_table](../tasks/auxiliary_table/README.md) |
| 86 | Personalized Maintenance Wrench Orientation | Put the wrench within my reach. | A, B | [wrench_orientation](../tasks/wrench_orientation/README.md) |
| 87 | Personalized Painter Speaker Volume | Adjust the speaker for me. | A, B | [painter_speaker_volume](../tasks/painter_speaker_volume/README.md) |
| 88 | Personalized Table Clearing Order | Clear the table. | A, B | [table_clearing](../tasks/table_clearing/README.md) |
| 89 | Presentation Tool Kit | Prepare my presentation kit. | A, B | [presentation_kit_preparation](../tasks/presentation_kit_preparation/README.md) |
| 90 | Personalized Approach Side | Put my water bottle on the side table. | A, B | [approach_side](../tasks/approach_side/README.md) |
| 91 | Personalized Cabinet Closing | Put the cereal away. | A, B | [cabinet_closing](../tasks/cabinet_closing/README.md) |
| 92 | Personalized Shared-Hallway Pickup | Put my things away. | A, B, C | [hallway_pickup](../tasks/hallway_pickup/README.md) |
| 93 | Personalized Stove Setup | Put the pots on the stove. | A, B, C | [stove_setup](../tasks/stove_setup/README.md) |
| 94 | Personalized Mug Storage | Put the mugs away. | A, B | [mug_storage](../tasks/mug_storage/README.md) |
| 95 | Adjustable Vanity Mirror | Adjust the mirror for me. | A, B | [mirror_adjustment](../tasks/mirror_adjustment/README.md) |
| 96 | Sliding Curtain Privacy | Set the curtains for me. | A, B, C | [curtain_positioning](../tasks/curtain_positioning/README.md) |
| 97 | Pet Feeding Station | Set up the feeding station. | A, B | [pet_feeding_setup](../tasks/pet_feeding_setup/README.md) |
| 98 | Folding Drying Rack | Prepare the drying rack. | A, B | [laundry_airer_setup](../tasks/laundry_airer_setup/README.md) |
| 99 | Serving Cart Arrangement | Prepare the serving cart. | A, B | [serving_cart_setup](../tasks/serving_cart_setup/README.md) |
| 100 | Articulated Monitor Viewing | Position the monitor for me. | A, B, C | [monitor_adjustment](../tasks/monitor_adjustment/README.md) |
