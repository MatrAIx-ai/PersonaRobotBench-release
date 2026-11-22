"""Source-verified HEAVY auxiliary worker; original controls and checker unchanged."""
import json
from pathlib import Path
import sys

from sign_cry_equivalence_probe import load_native


def main():
    mode = sys.argv[sys.argv.index('--mode') + 1] if '--mode' in sys.argv else None
    if mode == 'astra' or '--planner-spool' in sys.argv or '--profile-handoff' in sys.argv:
        raise ValueError('HEAVY task control worker never accepts model/public-profile execution')
    job = Path(__file__).resolve().parents[1]
    pin = json.loads((job / 'heavy_task_native_pin.json').read_text())
    native = load_native(job, pin['modules'])
    if mode is not None and mode not in native.LOWER_CONTROL_NAMES:
        raise ValueError('Only the twelve original HEAVY task control modes are admitted')
    return native.main()


if __name__ == '__main__':
    raise SystemExit(main())
