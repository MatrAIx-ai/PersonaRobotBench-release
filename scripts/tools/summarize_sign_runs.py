"""Print a report-ready summary of finished sign runs (reads stored records only; never rescores).

usage (from the worktree root): python -I scripts/tools/summarize_sign_runs.py <run dir name> ...
"""
import json
import sys
from pathlib import Path

W = Path('outputs/wlasl_team')


def read(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


for name in sys.argv[1:]:
    run = W / name
    v = read(run / 'episode/verification.json')
    if v is None:
        print(f'{name}: no verification.json')
        continue
    s = v.get('scoring', {})
    events = read(run / 'episode/autonomous_events.json') or []
    events = events.get('events', events) if isinstance(events, dict) else events
    failed = [e for e in events if e.get('result', {}).get('status') != 'success']
    audit = (read(run / 'full_inference_audit.json') or {}).get('status')
    decisions = v.get('astra_decisions', [])
    print(f"{name}: task {v['task_outcome']} physics {v.get('physics_validation')} autonomous {v.get('autonomous_status')} "
          f"decisions {len(decisions)} executed {len(events)} (failed {len(failed)}) audit {audit} "
          f"min_hand_hull {s.get('min_hand_hull_distance_m', float('nan')) * 1000:.1f} mm handshape {s.get('fraction_handshape')}")
    print('   failed checks:', [k for k, x in {**s.get('checks', {}), **s.get('physical_checks', {})}.items() if not x])
    for step in s.get('step_events', []):
        print(f"   {step['site']} ({step['handshape']}):",
              [(round(e['start_s'], 2), round(e['end_s'], 2), round(e['min_normal_m'] * 1000, 1), round(e['max_lateral_m'] * 1000, 1))
               for e in step['events']])
    for c in s.get('contacts', []):
        print('   contact', {k: (round(x, 4) if isinstance(x, float) else x) for k, x in c.items() if not isinstance(x, (list, dict))})
    for x in s.get('strokes', []):
        print('   stroke', {k: (round(y, 4) if isinstance(y, float) else y) for k, y in x.items() if not isinstance(y, (list, dict))})
    for n, d in enumerate(decisions):
        acts = ', '.join(f"{a['skill']}({a['object']},{a['target']})".replace(',none', '').replace('(none)', '') for a in d['actions'])
        print(f'   decision {n + 1}: {acts}')
    for e in failed:
        print(f"   refused: {e['action']['skill']} {e['action']['object']} {e['action']['target']}: {e['result'].get('reason', '')[:110]}")
