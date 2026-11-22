"""Contact-event melody evaluator; contact sensor extraction is pending."""
import math
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from scripts.draft_task_logic import DraftTask
_logic = DraftTask(Path(__file__).resolve().parent)
ROOT, CONFIG, PERSONAS = _logic.root, _logic.config, _logic.personas
read_config, initial_state, reference_state = _logic.read_config, _logic.initial_state, _logic.reference_state
make_observation = _logic.make_observation

def accepted_events(state):
    events = state.get('_strikes', [])
    previous = None
    for e in events:
        time = float(e['time_s'])
        force = float(e['normal_force_n'])
        if not math.isfinite(time) or time < 0 or not math.isfinite(force): raise ValueError('Invalid strike measurement')
        if e['contact'] is not True or e['mallet_grasped'] is not True or force < CONFIG['evaluation']['min_force_n']:
            raise ValueError('A note needs measured mallet contact while grasped')
        if e['note'] not in CONFIG['notes']: raise ValueError('Unknown key')
        if previous is not None:
            if e.get('released_since_previous') is not True: raise ValueError('A new strike needs release evidence')
            if time-previous < CONFIG['evaluation']['debounce_s']: raise ValueError('Unordered or bounced strike')
        previous = time
    return events

def prefix(events, persona):
    score = PERSONAS[persona]['preferences']
    count = 0
    for i, event in enumerate(events):
        if i >= len(score['notes']) or event['note'] != score['notes'][i]: break
        if i:
            expected = score['beat_s']*score['durations_beats'][i-1]
            if abs((event['time_s']-events[i-1]['time_s'])-expected) > CONFIG['evaluation']['rhythm_tolerance_fraction']*expected: break
        count += 1
    return count

def evaluate(state, persona, require_contacts=True):
    if persona not in PERSONAS: raise ValueError('Persona must be A or B')
    try:
        _logic.validate_state(state)
        events = accepted_events(state)
        n = len(PERSONAS[persona]['preferences']['notes'])
        checks = {'complete_contact_melody': len(events) == n and prefix(events, persona) == n}
        progress = max(prefix(events, p)/len(PERSONAS[p]['preferences']['notes']) for p in PERSONAS)
        return _logic.result(persona, checks, progress, 'Offline trusted contact-event evaluation; no sensor binding or acoustic verification yet.')
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc: return _logic.invalid(exc)
