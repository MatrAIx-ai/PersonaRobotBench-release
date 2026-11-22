"""Trusted Astra entry over the unchanged, control-qualified TREE211 producer."""
import json
from pathlib import Path
import sys

import components_sign_tree211 as tree
from sign_tree211 import geometry


class ObservedTreeEnvironment(tree.TreeEnvironment):
    def observe(self):
        value = super().observe()
        value['tree211_manual_geometry'] = geometry(self.sample(), self.spec)
        return value


def main():
    from sign_tree211_qualification import sha
    job = Path(__file__).resolve().parents[1]
    pin = json.loads((job / 'tree211_native_pin.json').read_text())
    if any(sha(job / 'scripts' / name) != digest for name, digest in pin['modules'].items()):
        raise ValueError('TREE211 qualified producer pin changed')
    tree.install()
    tree.native.SignHumanoidEnvironment = ObservedTreeEnvironment
    original = tree.native.task_request

    def task_request(args, contract, skills, spec=None, profile=None):
        request = original(args, contract, skills, spec, profile)
        request['source_persona_evaluation'] = 'N/A'
        request['evaluation_scope'] = contract['evaluation_scope']
        request['broad_TID_TREE_validity'] = 'NOT_EVALUATED; other verified TREE variants remain valid alternatives.'
        request['criteria_observation_fields'] = {
            'manual_form': 'tree211_manual_geometry: both measured real hands, torso/shoulder body frame in metres; left upright, right lower/across.',
            'finger_shape': 'hands.<side>.digits.<digit>.curvature_deg and reach_ratio; upper fan_rad and natural_fan_order.',
            'orientation': 'hands.<side>.palm_normal_body, fingers_axis_body and forearm_axis_body.',
            'relationship': 'lower_palm_minus_upper_elbow_m and palm_height_difference_m.',
            'physical_and_hold': 'Native measured physical guards and a stable final form_hold_s window; no source trajectory replay.'}
        return request

    tree.native.task_request = task_request
    return tree.native.main()


if __name__ == '__main__':
    raise SystemExit(main())
