"""Run a frozen signing runner with the source user context added to its public goal.

The runners, drivers and checkers stay byte-identical, so class gates remain valid. The goal packet is
the only channel the driver forwards to the model verbatim; this launcher appends the public context to
that packet while the runner writes it. Evaluator targets never enter this file.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--user-context', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    a, rest = p.parse_known_args()
    context = json.loads(a.user_context.read_text())
    private = {'criteria', 'constraints', 'minimum', 'maximum', 'tolerance_basis', 'neutral_value'}

    def check(value):
        if isinstance(value, dict):
            if private & set(value):
                raise ValueError('Evaluator targets must not enter the public context')
            for child in value.values():
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
    check(context)
    sys.path.insert(0, str(ROOT / 'scripts'))
    import signing_public_goal_v4 as goal
    builder = goal.public_goal
    goal.public_goal = lambda contract: {**builder(contract), 'source_user_context': context}
    sys.argv = [str(a.runner), *[x for x in rest if x != '--']]
    runpy.run_path(str(a.runner), run_name='__main__')


if __name__ == '__main__':
    main()
