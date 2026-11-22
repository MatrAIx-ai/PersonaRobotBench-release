"""Trusted exact-source public observations over unchanged qualified sign mechanics."""
import json
from pathlib import Path

from sign_source_equivalence_probe import load_native


def prepare_native(job):
    job = Path(job); pin = json.loads((job / 'source_equivalence_pin.json').read_text())
    native = load_native(job, pin)
    original_environment = native.SignHumanoidEnvironment
    kind = pin['kind']
    if kind == 'sister':
        from sign_sister_skill_interface import expose_body_contact
        expose_body_contact(native, pin['target_contract'])
    if kind in ('tree', 'sister'):
        import importlib
        module = importlib.import_module('sign_' + ('tree211' if kind == 'tree' else 'sister201'))
        class ObservedEnvironment(original_environment):
            def observe(self):
                value = super().observe()
                value[('tree211' if kind == 'tree' else 'sister201') + '_manual_geometry'] = module.geometry(self.sample(), self.spec)
                return value
        native.SignHumanoidEnvironment = ObservedEnvironment
    original_request = native.task_request
    def task_request(args, contract, skills, spec=None, profile=None):
        if contract != pin['target_contract']:
            raise ValueError('Runtime source contract differs from pinned exact target')
        request = original_request(args, contract, skills, spec, profile)
        request['source_persona_evaluation'] = contract['source_persona_evaluation']
        if contract.get('evaluation_scope') is not None:
            request['evaluation_scope'] = contract['evaluation_scope']
        request['mechanics_qualification_scope'] = (
            f"The scoped task mechanics were checked using the complete required controls at clip{pin['anchor_clip_id']}. "
            'Those traces retain that identity; this exact source requires new measured outcomes. Source persona remains unscored.')
        if kind == 'tree':
            request['criteria_observation_fields'] = dict(manual_form='tree211_manual_geometry: measured hands in torso/shoulder frame, left upright over lower right forearm.',
                finger_shape='hands.<side>.digits curvature_deg/reach_ratio, fan_rad/natural_fan_order.',
                orientation='palm_normal_body, fingers_axis_body, forearm_axis_body.',
                relationship='lower_palm_minus_upper_elbow_m and palm_height_difference_m; hold for form_hold_s.')
        elif kind == 'sister':
            request['criteria_observation_fields'] = dict(manual_form='sister201_manual_geometry: paired right fingers at chin then rise; left stays still.',
                finger_shape='digits curvature_deg/reach_ratio, paired_axis_dot and paired_joint_separation_max_m.',
                contact='chin_offsets_m.<index|middle>.normal_m/lateral_m for contact_min_s.',
                rise='pair_center_body_m z rises after contact while paired fingers remain open.')
        if kind in ('tree', 'sister'):
            request['broad_sign_validity'] = contract['evaluation_scope']['alternative_variants']
        return request
    native.task_request = task_request
    return native


def main():
    return prepare_native(Path(__file__).resolve().parents[1]).main()


if __name__ == '__main__':
    raise SystemExit(main())
