"""Start the G1 walking driver with the source user context added to its model task.

Lives in the frozen job. Patching the planner keeps the driver byte-identical to the one the scripted
controls validated. Evaluator targets never enter this context.
"""
import json
import runpy
import sys
from pathlib import Path

import v2d_autonomous_policy as policy

context = json.loads(Path('source_user_context.json').read_text())
planner_init = policy.AutonomousPlanner.__init__


def with_context(self, spool, task, *args, **kwargs):
    task['source_user_context'] = context
    planner_init(self, spool, task, *args, **kwargs)


policy.AutonomousPlanner.__init__ = with_context
sys.argv = ['scripts/v2d_g1_walk_control.py', *sys.argv[1:]]
runpy.run_path('scripts/v2d_g1_walk_control.py', run_name='__main__')
