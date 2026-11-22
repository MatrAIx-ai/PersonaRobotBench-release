"""Physical execution diagnostics independent of a scripted phase naming scheme.

The original driver diagnostic is retained verbatim. Contact, rise and furniture
thresholds below are the existing controller's thresholds; only interval binding
changes from fixed label strings to the actions that were actually executed.
"""
import numpy as np

TRANSPORT_SKILLS = {'move', 'align_head', 'seat'}


def score(spec, trace, events, report):
    prior = {k: report.get(k) for k in ('verified_transfer_pass', 'acquisition',
             'transport_hand_contact_fraction', 'max_robot_furniture_contact_N', 'hold_pass')}
    checks = {'controller_completed': not bool(report.get('error')),
              'initial_state_ready': report.get('initial_state_ready') is True,
              'physical_simulation_completed': report.get('physics_validation') == 'PASS'}
    if spec['task_group'] == 'open_jar':
        checks['both_objects_securely_held_in_final_window'] = report.get('hold_pass') is True
        return dict(version='autonomous_physics_quality_v1', outcome='PASS' if all(checks.values()) else 'FAIL',
                    checks=checks, archived_scripted_diagnostic=prior,
                    scope='Existing measured jar/lid final grasp diagnostics; not an all-body collision audit.')
    objects = [p['object'] for p in spec['contact_transfer']['plans']]
    measurements = {}
    for name in objects:
        spans = [(e['start_s'], e['end_s']) for e in events
                 if e['action']['object'] == name and e['action']['skill'] in TRANSPORT_SKILLS
                 and e['end_s'] > e['start_s']]
        rows = [f for f in trace if any(start-1e-8 <= f['t'] <= end+1e-8 for start, end in spans)]
        contacts = [f['objects'][name]['hand_contact_N'] for f in rows]
        fraction = sum(v > .1 for v in contacts)/max(1,len(contacts))
        rise = max((f['objects'][name]['position'][2]-trace[0]['objects'][name]['position'][2] for f in rows), default=0.)
        measurements[name] = dict(transport_samples=len(rows), transport_hand_contact_fraction=fraction,
                                  maximum_measured_rise_m=float(rise))
        checks[name+':transport_has_samples'] = len(rows) > 1
        checks[name+':sustained_hand_contact'] = fraction > .95
        if not spec.get('headphone'):
            checks[name+':acquired_clear_of_source'] = rise > .08
    maximum = report.get('max_robot_furniture_contact_N')
    checks['robot_clear_of_furniture'] = maximum is not None and np.isfinite(maximum) and maximum < .1
    if spec['task_group'] == 'headphone_take_off':
        final = [f for f in trace if f['t'] >= trace[-1]['t']-spec['config']['time_window_rules']['hold_s']]
        checks['takeoff_finishes_held'] = bool(final) and all(f['objects']['headphone']['hand_contact_N'] > .1 for f in final)
    checks={k:bool(v) for k,v in checks.items()}
    return dict(version='autonomous_physics_quality_v1', outcome='PASS' if all(checks.values()) else 'FAIL',
                checks=checks, measurements=measurements, archived_scripted_diagnostic=prior,
                scope='Actual executed transport intervals; task and object-state checks remain separate. Original scripted phase diagnostic is preserved, not overwritten.')
