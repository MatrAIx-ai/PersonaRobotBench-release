"""Trusted Astra entry over the unchanged, control-qualified SISTER201 producer."""
import json
from pathlib import Path
import sys

import components_sign_sister201 as sister
from sign_sister201 import geometry


class ObservedSisterEnvironment(sister.SisterEnvironment):
    def observe(self):
        value = super().observe()
        value['sister201_manual_geometry'] = geometry(self.sample(), self.spec)
        return value


def main():
    from sign_sister201_qualification import sha
    job = Path(__file__).resolve().parents[1]
    pin = json.loads((job / 'sister201_native_pin.json').read_text())
    if any(sha(job / 'scripts' / name) != digest for name, digest in pin['modules'].items()):
        raise ValueError('SISTER201 qualified producer pin changed')
    sister.install()
    from sign_sister_skill_interface import expose_body_contact
    contract = json.loads(next((job / 'configs/tasks').glob('*.json')).read_text())
    expose_body_contact(sister.native, contract)
    sister.native.SignHumanoidEnvironment = ObservedSisterEnvironment
    original = sister.native.task_request

    def task_request(args, contract, skills, spec=None, profile=None):
        request = original(args, contract, skills, spec, profile)
        request['source_persona_evaluation'] = 'N/A'
        request['evaluation_scope'] = contract['evaluation_scope']
        request['broad_TID_SISTER_validity'] = 'NOT_EVALUATED; other verified SISTER variants, including the documented chin-to-cheek form, remain valid alternatives.'
        request['criteria_observation_fields'] = {
            'manual_form': 'sister201_manual_geometry: measured right paired fingers at chin then raised; left hand stays still. Torso/shoulder body frame, metres.',
            'finger_shape': 'hands.right.digits.<digit>.curvature_deg and reach_ratio; paired_axis_dot and paired_joint_separation_max_m require adjacent index/middle fingers.',
            'contact': 'chin_offsets_m.<index|middle>.normal_m and lateral_m; both fingertips must remain within the declared contact bands for contact_min_s.',
            'orientation': 'paired_axes_body.<index|middle> point upward; hands.right.palm_normal_body faces the body at contact. Palm direction after contact is unconstrained.',
            'rise': 'pair_center_body_m z rises from the final paired chin-contact sample; hold the paired finger shape through the final hold.',
            'physical_and_hold': 'Native measured physical guards and a stable final_hold_s window; no source trajectory replay.'}
        return request

    sister.native.task_request = task_request
    return sister.native.main()


if __name__ == '__main__':
    raise SystemExit(main())
