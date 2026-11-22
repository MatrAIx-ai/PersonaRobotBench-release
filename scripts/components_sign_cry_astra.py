"""Run unchanged CRY native physics/checker bytes for an exact opted-in source."""
import json
from pathlib import Path

from sign_cry_equivalence_probe import load_native


def main():
    job = Path(__file__).resolve().parents[1]
    pin = json.loads((job / 'cry_native_pin.json').read_text())
    native = load_native(job, pin['modules'])
    # Source applicability remains the target's own N/A or pending state, even
    # when a public profile is present. No source-persona scorer is installed.
    original = native.task_request
    def task_request(args, contract, skills, spec=None, profile=None):
        request = original(args, contract, skills, spec, profile)
        request['source_persona_evaluation'] = contract['source_persona_evaluation']
        request['evaluation_scope'] = contract['evaluation_scope']
        request['mechanics_qualification_scope'] = (
            'The scoped manual task mechanics were checked with nine authored clip255 controls. '
            'Those controls are not this source motion or persona evidence; this episode requires new measured outcomes.')
        return request
    native.task_request = task_request
    return native.main()


if __name__ == '__main__':
    raise SystemExit(main())
