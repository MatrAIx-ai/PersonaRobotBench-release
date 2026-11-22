"""Derive pickup and transfer evidence for the authoritative trajectory scorer."""
import math
from tasks.breakfast_preparation.task_logic import food_bounds, on_plate


def summarize_execution(rows, selected, dt):
    if not rows or not math.isfinite(dt) or dt <= 0:
        raise ValueError('A nonempty trace and positive finite physics dt are required')
    if [row['step'] for row in rows] != list(range(len(rows))):
        raise ValueError('Trace must contain consecutive physics steps starting at zero')
    first = rows[0]['objects']
    base = food_bounds(first)[selected][0][2]
    run = longest = 0
    start = None
    airborne_transport = 0.
    transported = False
    max_lift = 0.
    max_transport = 0.
    food_path = '/World/Objects/' + selected
    for row in rows:
        state = row['objects']
        lift = food_bounds(state)[selected][0][2] - base
        max_lift = max(max_lift, lift)
        max_transport = max(max_transport, math.dist(state[selected]['position'][:2], first[selected]['position'][:2]))
        hands = {side:set() for side in ("left","right")}
        for event in row['contacts']:
            if food_path not in event['actors'] or event['impulse_Ns'] <= 1e-6:
                continue
            for actor in event['actors']:
                if actor.startswith('/World/Robot/'):
                    for side,fingers in hands.items():
                        fingers.update(f for f in ('thumb','index','middle') if side+'_hand_'+f+'_' in actor)
        bilateral = any('thumb' in fingers and bool(fingers & {'index','middle'}) for fingers in hands.values())
        if lift > .04 and bilateral:
            if run == 0:
                start = state[selected]['position'][:2]
            run += 1
            distance = math.dist(state[selected]['position'][:2], start)
            airborne_transport = max(airborne_transport, distance)
            transported |= (run - 1) * dt >= .10 and distance > .10
        else:
            run = 0
            start = None
        longest = max(longest, run)
    delivered = on_plate(food_bounds(rows[-1]['objects'])[selected])
    return {
        'selected_food': selected,
        'physics_steps': len(rows) - 1,
        'max_bottom_lift_m': max_lift,
        'max_horizontal_displacement_m': max_transport,
        'max_airborne_bilateral_transport_m': airborne_transport,
        'longest_bilateral_grasp_while_lifted_s': max(0, longest - 1) * dt,
        'delivered_to_plate': delivered,
        'physical_transfer_verified': bool(transported and delivered),
        'scope': 'Measured native thumb/finger contacts while airborne and physical transfer. Final persona, release and settling are scored separately.',
    }
