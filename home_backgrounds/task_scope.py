"""Shared furnished-background scope, distinct from the full task registry.

Some packages have independently maintained worksites and preview workflows.
The shared background build, capture and publication pipeline excludes them
so their task-specific environments remain under their packages' control.
"""
from scripts.task_registry import ALL_TASKS


BACKGROUND_EXCLUSIONS = {
    folder: (
        f"Task {number} uses an independently maintained worksite and its own previews; "
        "shared furnished-background generation, capture and publication exclude this package."
    )
    for number, folder in (
        (82, "masonry_workbench"),
        (83, "marking_tool_preparation"),
        (84, "hardhat_selection"),
        (85, "auxiliary_table"),
        (86, "wrench_orientation"),
        (87, "painter_speaker_volume"),
        (14, "whiteboard_reset"),
        (25, "document_camera_setup"),
        (30, "socket_set_preparation"),
        (33, "drill_press_setup"),
        (34, "inspection_turntable_setup"),
        (51, "stamp_press_operation"),
        (89, "presentation_kit_preparation"),
    )
}

# Keep a completed publication stable when contributors extend the registry.
# Tasks 20/21 were integrated later and are outside this completed background batch.
# Independently maintained packages use their task-local previews.
BACKGROUND_TASK_IDS = frozenset(range(1, 101)) - {20, 21, 82, 83, 84, 85, 86, 87}
BACKGROUND_TASKS = [task for task in ALL_TASKS
                    if task[0] in BACKGROUND_TASK_IDS and task[2] not in BACKGROUND_EXCLUSIONS]
