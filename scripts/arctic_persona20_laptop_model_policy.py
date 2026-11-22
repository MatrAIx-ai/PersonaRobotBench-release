"""Source413 public cross-part binding; original bounded native action API."""
import copy

import arctic_g1_astra_policy as original
import arctic_persona20_laptop_cross_part as cross
from arctic_persona20_laptop_gate import gate_controls

# These objects are reused directly, not reimplemented or globally patched.
MODEL, EFFORT = original.MODEL, original.EFFORT
MAX_DECISIONS, MAX_ACTIONS, MAX_SIM_SECONDS = (
    original.MAX_DECISIONS, original.MAX_ACTIONS, original.MAX_SIM_SECONDS)
require, same, json_hash = original.require, original.same, original.json_hash
response_schema, decode_action = original.response_schema, original.decode_action
AutonomousPlanner, run_loop = original.AutonomousPlanner, original.run_loop


def build_task(candidate, sensor_binding, profile, contract_hash):
    require(candidate['number'] == 413, 'Only own source413 is admitted')
    bound = cross.binding_from_spec(sensor_binding)
    task = original.build_task(candidate, sensor_binding, profile, contract_hash)
    task['task_semantics_version'] = 'arctic.laptop_fixed_cross_part_model/2'
    task['grasp_binding'] = copy.deepcopy(bound)
    task['additional_physical_quality_criteria'] = copy.deepcopy(cross.CONTRACT)
    task['measurement_scope'] = (
        'Each finger has a prospectively fixed real object-body target: selected index TOP, '
        'opposing thumb BASE. Forces are measured separately without adding forces from '
        'other bodies. Each finger is checked against its worst measured slip across both '
        'real laptop parts. Both object parts, hinge and support contacts remain observed. '
        'Original numeric task/quality thresholds and native motor limits remain unchanged.')
    original._check_no_answer_inputs(task)
    return task


def public_observation(frame, candidate):
    require(candidate['number'] == 413 and 'cross_part_binding' in frame,
            'A legacy or foreign measured frame cannot enter the cross-part actor')
    result = original.public_observation(frame, candidate)
    result['fixed_hand_object_pairs'] = copy.deepcopy(frame['cross_part_binding'])
    result['all_measured_hand_object_part_patches'] = copy.deepcopy(
        frame['explicit_hand_body_other_part_contact_patches'])
    # The original fingerprint covers the complete raw frame, including these
    # fields. Invalid contact rows remain invalid and are never cached/dropped.
    original._check_no_answer_inputs(result)
    return result


class AstraEnvironment(original.AstraEnvironment):
    def observe(self):
        return public_observation(self.sample(), self.candidate)
