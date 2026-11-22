"""Measure camera distance, elevation, aim and native held-viewpoint evidence."""
import math
import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parents[1])]
from scripts.draft_task_logic import DraftTask
from scripts.persona_task_logic import rotation, edge_distance
_logic=DraftTask(Path(__file__).resolve().parent)
ROOT,CONFIG,PERSONAS=_logic.root,_logic.config,_logic.personas
read_config,initial_state,reference_state=_logic.read_config,_logic.initial_state,_logic.reference_state
make_observation=_logic.make_observation

def viewpoint(state):
    pose=state['camera'];r=rotation(pose['orientation_wxyz'])
    eye=[pose['position'][i]+sum(r[i][j]*CONFIG['camera_optics']['local_position'][j] for j in range(3)) for i in range(3)]
    delta=[state['product']['position'][i]-eye[i] for i in range(3)]
    distance=math.sqrt(sum(v*v for v in delta))
    if distance<1e-6:raise ValueError('Camera at product center')
    cosine=sum(r[i][1]*delta[i] for i in range(3))/distance
    return {'distance_m':distance,'elevation_deg':math.degrees(math.asin(max(-1,min(1,-delta[2]/distance)))),
            'aim_error_deg':math.degrees(math.acos(max(-1,min(1,cosine)))),'horizontal_offset_m':math.hypot(delta[0],delta[1])}

def _evaluate_state(state,persona):
    if persona not in PERSONAS:raise ValueError('Unknown photography persona')
    try:
        boxes=_logic.validate_state(state);metrics=viewpoint(state)
        prefs=PERSONAS[persona]['preferences'];initial=initial_state()
        lifted=boxes['camera'][0][2]>CONFIG['table']['surface_z']+CONFIG['evaluation']['pickup_height_m']
        checks={'background_unchanged':all(_logic.matches(state,n,initial[n]) for n in initial if n!='camera'),
                'camera_clear':lifted and all(edge_distance(boxes['camera'],b)>.001 for n,b in boxes.items() if n!='camera'),
                'distance':prefs['distance_m'][0]<=metrics['distance_m']<=prefs['distance_m'][1],
                'elevation':prefs['elevation_deg'][0]-1e-6<=metrics['elevation_deg']<=prefs['elevation_deg'][1]+1e-6,
                'aimed_at_product':metrics['aim_error_deg']<=CONFIG['evaluation']['aim_tolerance_deg']}
        if persona=='C':checks['over_product']=metrics['horizontal_offset_m']<=.04
        # Physical progress is independent of the requested persona.
        progress=.5 if lifted else 0.
        if lifted and metrics['aim_error_deg']<=CONFIG['evaluation']['aim_tolerance_deg']:progress=1.
        result=_logic.result(persona,checks,progress,'Geometry-only reference fixture')
        result['metrics'].update(metrics);return result
    except (AttributeError,KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:return _logic.invalid(exc)


def evaluate(state, persona, require_contacts=True):
    """Formal scoring requires measured history; geometry fixtures are explicit."""
    if persona not in PERSONAS:
        raise ValueError('Unknown persona')
    if not require_contacts:
        return _evaluate_state(state, persona)
    from scripts.manipulation_scoring import require_final_state
    try:
        rows=state.get('_trajectory', [])
        require_final_state(state, rows, CONFIG['objects'])
        return evaluate_episode(rows, persona)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        result=_evaluate_state(state, persona)
        result['checks']['complete_trajectory']=False
        result.update(success=False, task_execution_verified=False, error=str(exc),
                      evaluation_scope='Measured full-trajectory scoring')
        return result


def evaluate_episode(rows, persona):
    """Authoritative scorer shared by the live adapter and offline replay."""
    if persona not in PERSONAS:
        raise ValueError('Unknown persona')
    from scripts.manipulation_scoring import validate_trace
    from tasks.product_photography.execution_evidence import summarize_execution
    try:
        dt=validate_trace(rows, _logic)
        evidence=summarize_execution(rows, persona, dt)
        result=_evaluate_state(rows[-1]['objects'],persona)
        result['checks']['native_grasp_and_hold']=evidence['physical_hold_verified']
        result['checks']['complete_trajectory']=True
        result['success']=all(result['checks'].values())
        result.update(task_execution_verified=result['success'], execution_evidence=evidence,
                      evaluation_scope='Measured full-trajectory scoring')
        return result
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as exc:
        result=_logic.invalid(exc)
        result['task_execution_verified']=False
        return result
