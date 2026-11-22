"""Copy a frozen465 configuration to fresh storage,without launching anything."""
import argparse
import json
from pathlib import Path
import b07_v2dfix_grab465 as c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--new-run', type=Path, required=True)
    a = p.parse_args()
    original = c.read(a.source)
    c.require(original['schema'] == 'b07_v2dfix_grab465_plan.v1' and original['id'] == 465,
              'Expected frozen465 plan')
    c.require(not a.new_run.exists(), 'New run directory must be unused')
    plan = json.loads(json.dumps(original))
    plan['output'] = str(a.new_run.resolve() / 'actual_wrong_goal_short_relocation')
    plan['argv'][plan['argv'].index('--output') + 1] = plan['output']
    # All numerical physics/controller values and exact source versions stay intact.
    changed = [k for k in original if original[k] != plan[k]]
    c.require(set(changed) == {'output', 'argv'}, 'Unexpected configuration change')
    a.new_run.mkdir(parents=True)
    destination = a.new_run / 'plan.private.json'
    c.save(destination, plan)
    print(json.dumps({'plan': str(destination), 'sha256': c.sha(destination),
                      'new_storage_only': True, 'SDK_started': False}))


if __name__ == '__main__':
    main()
