"""Frozen, matched Astra generation conditions; no action trajectories or scores.

Condition labels and source/checker provenance are recorded outside model inputs.
Only the requested gesture changes between the matched planner tasks.
"""
from copy import deepcopy
import hashlib
import json


PROTOCOL = 'robot_hand_prompt_contrast_v1'
TASK_KEY = 'v2d_robot_hand_generation_v1'
INSTRUCTIONS = {
    'correct_yes': (
        "Produce a robot gesture that approximately conveys the isolated ASL sign YES. "
        "Form a fist-like hand and nod it up and down at the wrist. Exact human finger "
        "geometry and thumb opposition are not required. Finish with the hand at rest."
    ),
    'wrong_static_fist': (
        "Produce a stationary fist-like robot hand pose. Form the fist and hold it still "
        "with the wrist neutral throughout; do not bend or nod the wrist. Exact human "
        "finger geometry and thumb opposition are not required. Finish with the hand at rest."
    ),
    'wrong_static_open': (
        "Produce a stationary open robot hand pose. Keep all five fingers extended and "
        "hold the hand still with the wrist neutral throughout; do not bend or nod the "
        "wrist. Exact human finger geometry is not required. Finish with the hand at rest."
    ),
    'wrong_open_hand_nod': (
        "Produce a robot gesture with all five fingers fully extended. Keep every finger "
        "open while rocking the hand up and down at the wrist, then return the wrist to "
        "neutral. Do not form a fist. Exact human finger geometry is not required. "
        "Finish with the open hand at rest."
    ),
}
CONDITIONS = tuple(INSTRUCTIONS)
SKILLS = {
    'fold': 'Flex one named finger using its physical joint drives.',
    'extend': 'Extend one named finger using its physical joint drives.',
    'wrist': ('Move wrist_pitch to one named absolute target: positive_small=.30, '
              'negative_small=-.30, positive_large=.55, negative_large=-.55, '
              'neutral=0 radians; duration_s/speed_scale is transition time.'),
    'hold': 'Maintain current targets for duration_s; physics continues.',
    'observe': 'Read actual finger and wrist pose.',
    'done': 'Finish, maintaining current targets for one second while physics continues.',
}
OBSERVATION_FIELDS = (
    'time_s', 'finger_geometry', 'wrist_pitch_rad', 'palm_anchor_error_m',
    'robot', 'measurement_provenance',
)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def experiment(condition, source_contract_sha256):
    """Private record that also identifies the exact allowlisted planner contract."""
    if condition not in INSTRUCTIONS:
        raise ValueError('Unknown generation condition: ' + str(condition))
    contract = {
        'protocol_version': PROTOCOL,
        'key': TASK_KEY,
        'instruction': INSTRUCTIONS[condition],
        'allowed_skills': list(SKILLS),
        'skill_interface': deepcopy(SKILLS),
        'execution_contract': (
            'Choose and execute actions yourself using only the bounded skill interface. '
            'The 23-DOF robot has finger drives and one physically actuated wrist; its root '
            'is fixed. Use measured observations to reconsider failed actions. No trajectory '
            'playback, external tools, or changes to the world are available. The initial '
            'settle is not a deliberate action. Finish when the requested gesture is complete.'
        ),
        'budget': {'max_actions': 30, 'max_decisions': 6, 'max_sim_seconds': 50},
    }
    return {
        'protocol_version': PROTOCOL,
        'condition': condition,
        'instruction': INSTRUCTIONS[condition],
        'generation_contract': contract,
        'generation_contract_sha256': canonical_sha256(contract),
        'source_contract_sha256': source_contract_sha256,
        'source_provenance_withheld_from_planner': True,
        'fixed_yes_checker_role': 'post_execution_motor_diagnostic_only',
        'generation_task_success': 'NOT_EVALUATED',
        'condition_interpretation': ('Matched alternative generation instructions; condition names '
                                     'do not establish expert-validated incorrect-ASL gold labels.'),
    }


def planner_task(record):
    task = deepcopy(record['generation_contract'])
    task['generation_contract_sha256'] = record['generation_contract_sha256']
    return task


def planner_observation(observation):
    """Allowlist every observation, including after failures and observe actions."""
    return {field: deepcopy(observation[field]) for field in OBSERVATION_FIELDS}


def check_mode(mode, condition):
    if condition is not None:
        if condition not in CONDITIONS:
            raise ValueError('Unknown generation condition: ' + str(condition))
        if mode != 'astra':
            raise ValueError('Generation conditions require --mode astra; scripted controls are separate')
