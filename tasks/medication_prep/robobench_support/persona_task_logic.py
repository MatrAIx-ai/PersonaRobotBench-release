"""Shared geometric task logic for the compact persona environments, including the medical suite."""
import json
import math
from pathlib import Path


def rotation(q):
    if len(q)!=4 or not all(math.isfinite(float(v)) for v in q):
        raise ValueError('Invalid orientation')
    norm=math.sqrt(sum(float(v)**2 for v in q))
    if norm<1e-8:raise ValueError('Zero quaternion')
    w,x,y,z=(float(v)/norm for v in q)
    return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]


def edge_distance(a,b):
    return math.sqrt(sum(max(a[0][i]-b[1][i],b[0][i]-a[1][i],0)**2 for i in range(3)))


def inside_xy(box,x,y,tol=.004):
    """Footprint of an axis-aligned box lies inside the x/y ranges (medical-suite regions)."""
    return box[0][0]>=x[0]-tol and box[1][0]<=x[1]+tol and box[0][1]>=y[0]-tol and box[1][1]<=y[1]+tol


def overlaps_xy(box,x,y):
    return box[0][0]<x[1] and box[1][0]>x[0] and box[0][1]<y[1] and box[1][1]>y[0]


def rests_at(box,z,tol):
    return abs(box[0][2]-z)<tol


class TaskLogic:
    def __init__(self,root):
        self.root=Path(root)
        self.config=self.read_config('task.json')
        self.personas=self.read_config('personas.json')

    def read_config(self,name):
        return json.loads((self.root/'config'/name).read_text())

    def initial_state(self):
        return {name:{'position':list(cfg['initial_position']),
                      'orientation_wxyz':list(cfg.get('initial_orientation_wxyz',[1,0,0,0]))}
                for name,cfg in self.config['objects'].items()}

    def reference_state(self,persona):
        state=self.initial_state()
        for name,pose in self.read_config('reference_goals.json')[persona].items():
            state[name].update(pose)
        return state

    def make_observation(self,state,persona):
        if persona not in self.personas:raise ValueError('Persona must be A or B')
        return {'instruction':self.config['instruction'],'current_user':persona,
                'persona':self.personas[persona],'objects':state,
                'object_semantics':{n:{'kind':v['kind']} for n,v in self.config['objects'].items()},
                'observation_source':'simulator_ground_truth; robot sensor streams are not configured'}

    rotation=staticmethod(rotation)

    def evaluate(self,state,persona,require_contacts=True):
        if persona not in self.personas:raise ValueError('Persona must be A or B')
        checks={}
        try:
            boxes={}
            for name,cfg in self.config['objects'].items():
                pose=state[name]; p=pose['position'];r=rotation(pose['orientation_wxyz'])
                if len(p)!=3 or not all(math.isfinite(float(x)) for x in p):raise ValueError('Invalid position')
                sz=cfg['size'];half=[sum(abs(r[i][j])*sz[j]/2 for j in range(3)) for i in range(3)]
                offset=cfg.get('bounds_offset',[0,0,0]);center=[p[i]+sum(r[i][j]*offset[j] for j in range(3)) for i in range(3)]
                boxes[name]=([center[i]-half[i] for i in range(3)],[center[i]+half[i] for i in range(3)])
                checks[name+'_upright']=r[2][2]>=.95
            names=list(boxes)
            for i,a in enumerate(names):
                for b in names[i+1:]:
                    checks[a+'_'+b+'_separate']=edge_distance(boxes[a],boxes[b])>.001
            typ=self.config['task_type'];prefs=self.personas[persona]['preferences']
            if typ=='dining':
                for name in ('chopsticks','spoon','fork','knife'):
                    p=state[name]['position']
                    selected=name in prefs['utensils']
                    checks[name+'_correct_selection']=(p[1]>.08 and (p[0]<-.14 if name in ('chopsticks','spoon') else p[0]>.14)) if selected else p[1]<-.12
                    checks[name+'_on_table']=abs(boxes[name][0][2]-.78)<.025
                p=state['drink']['position'];checks['drink_side']=(p[0]>.28 if prefs['drink_side']=='right' else p[0]<-.28) and p[1]>.04
                checks['drink_on_table']=abs(boxes['drink'][0][2]-.78)<.025
            elif typ=='bedside':
                phone=state['phone']['position'];water=state['water']['position'];glasses=state['glasses']['position']
                checks['phone_side']=phone[0]<-.10 if prefs['phone_side']=='left' else phone[0]>.12
                checks['water_distance_from_bed']=water[0]<-.20 if prefs['water_distance']=='near' else water[0]>.35
                if prefs['glasses']=='inside_case':
                    checks['glasses_inside_case']=.34<=glasses[0]<=.50 and .135<=glasses[1]<=.225
                else:
                    checks['glasses_beside_phone']=edge_distance(boxes['glasses'],boxes['phone'])<=.08 and not (.34<=glasses[0]<=.50 and .135<=glasses[1]<=.225)
                for name in names:
                    checks[name+'_on_table']=abs(boxes[name][0][2]-.72)<.03
            elif typ=='handover':
                p=state['mug']['position'];r=rotation(state['mug']['orientation_wxyz'])
                side=-1 if prefs['side']=='left' else 1
                checks['mug_at_receiver']=abs(p[0]-side*.43)<.08 and abs(p[1]-.34)<.07 and abs(boxes['mug'][0][2]-.92)<.025
                checks['handle_facing_'+prefs['handle']]=r[0][0]*side>.85
            elif typ=='living':
                for name,dest in prefs.items():
                    p=state[name]['position'];bottom=boxes[name][0][2]
                    if dest=='right_sofa':ok=.25<p[0]<.52 and .40<p[1]<.68 and abs(bottom-.52)<.025
                    elif dest=='armrest':ok=.69<p[0]<.88 and .43<p[1]<.67 and abs(bottom-.69)<.025
                    elif dest=='sofa':ok=-.45<p[0]<.20 and .43<p[1]<.67 and abs(bottom-.52)<.025
                    elif dest=='coffee_table':ok=abs(p[0])<.40 and -.47<p[1]<-.10 and abs(bottom-.42)<.025
                    elif dest=='side_table':ok=1.03<p[0]<1.28 and -.13<p[1]<.20 and abs(bottom-.56)<.025
                    else:raise ValueError('Unknown destination')
                    checks[name+'_at_'+dest]=ok
            elif typ in MEDICAL_EVALUATORS:MEDICAL_EVALUATORS[typ](self,state,prefs,boxes,checks)
            else:raise ValueError('Unknown task type')
        except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
            return {'success':False,'checks':{'valid_state':False},'error':str(exc)}
        return {'success':bool(checks) and all(checks.values()),'persona':persona,'checks':checks,
                'evaluation_scope':'geometric placement and orientation; runtime adds settling check'}


# Medical suite (tasks 13-16).  Regions come from config/task.json "layout", the
# same numbers the scene builder uses, so geometry and scoring cannot drift apart.

def horizontal_gap(box,point):
    """Horizontal distance from a point to the nearest edge of a box footprint (0 when above it)."""
    return math.hypot(max(box[0][0]-point[0],0,point[0]-box[1][0]),max(box[0][1]-point[1],0,point[1]-box[1][1]))


def evaluate_overbed(logic,state,prefs,boxes,checks):
    L=logic.config['layout'];T=L['overbed_table'];C=L['side_cabinet'];P=L['patient'];tol=L['surface_tolerance_m']
    def shoulder(hand):
        # The patient faces the robot, so the anatomical left hand side is +X when left_hand_side_sign is 1.
        sign=P['left_hand_side_sign']*(1 if hand=='left' else -1)
        return (P['midline_x']+sign*P['shoulder_offset_x'],P['shoulder_y'])
    usable=shoulder(prefs['usable_hand'])
    for name in logic.config['objects']:
        b=boxes[name];dest=prefs[name]
        if dest in ('patient_left','patient_right'):
            checks[name+'_on_overbed_table']=inside_xy(b,T['x'],T['y']) and rests_at(b,T['surface_z'],tol)
            sign=P['left_hand_side_sign']*(1 if dest=='patient_left' else -1)
            checks[name+'_on_'+dest+'_side']=b[0][0]>P['midline_x'] if sign>0 else b[1][0]<P['midline_x']
            checks[name+'_within_reach_of_usable_hand']=horizontal_gap(b,usable)<=L['reach_radius_m']
        elif dest=='side_cabinet':
            checks[name+'_moved_to_side_cabinet']=inside_xy(b,C['x'],C['y']) and rests_at(b,C['surface_z'],tol)
            checks[name+'_out_of_patient_reach']=min(horizontal_gap(b,shoulder(h)) for h in ('left','right'))>L['reach_radius_m']
        else:raise ValueError('Unknown destination')


def evaluate_medication(logic,state,prefs,boxes,checks):
    L=logic.config['layout'];tol=L['surface_tolerance_m'];tray=L['serving_tray'];caddy=L['medication_caddy'];K=L['counter']
    on_tray=lambda b:inside_xy(b,tray['inner_x'],tray['inner_y']) and rests_at(b,tray['floor_z'],tol)
    for name,cfg in logic.config['objects'].items():
        b=boxes[name]
        if cfg['shape']=='pill_bottle':
            if name in prefs['morning_medications']:checks[name+'_on_serving_tray']=on_tray(b)
            else:checks[name+'_left_in_caddy']=inside_xy(b,caddy['inner_x'],caddy['inner_y']) and rests_at(b,caddy['floor_z'],tol)
        elif name==prefs['vehicle']:checks[name+'_on_serving_tray']=on_tray(b)
        else:checks[name+'_left_in_cup_storage']=inside_xy(b,K['x'],K['y']) and rests_at(b,K['surface_z'],tol) and b[0][1]>=L['cup_storage_min_y']


def evaluate_mayo(logic,state,prefs,boxes,checks):
    L=logic.config['layout'];tol=L['surface_tolerance_m'];M=L['mayo_tray'];B=L['back_table'];N=L['neutral_zones']
    card=prefs['mayo_instruments'];cos_min=L['instrument_alignment_min_cos']
    for name,cfg in logic.config['objects'].items():
        b=boxes[name];r=rotation(state[name]['orientation_wxyz'])
        if name not in card:
            checks[name+'_left_on_back_table']=inside_xy(b,B['x'],B['y']) and rests_at(b,B['surface_z'],tol)
        elif cfg.get('sharp'):
            zone=prefs['neutral_zone'];pad=N['pads'][zone]
            checks[name+'_in_'+zone]=inside_xy(b,pad['x'],pad['y']) and rests_at(b,N['top_z'],tol)
            blade=[sum(r[i][j]*cfg['blade_axis_local'][j] for j in range(3)) for i in range(3)]
            # The surgeon stands at +Y facing the robot: handle toward the surgeon means the blade points to -Y.
            checks[name+'_handle_toward_surgeon']=blade[1]<=-cos_min
        else:
            checks[name+'_on_mayo_tray']=inside_xy(b,M['inner_x'],M['inner_y']) and rests_at(b,M['floor_z'],tol)
            checks[name+'_outside_neutral_zones']=not any(overlaps_xy(b,p['x'],p['y']) for p in N['pads'].values())
            checks[name+'_parallel_to_tray']=abs(r[1][1])>=cos_min


def evaluate_phlebotomy(logic,state,prefs,boxes,checks):
    L=logic.config['layout'];R=L['draw_rack'];S=L['supply_rack'];tx=L['slot_tolerance_m'];tz=L['floor_tolerance_m']
    order=prefs['draw_order']
    def in_well(name,rack,wells):
        p=state[name]['position']
        return any(abs(p[0]-x)<=tx for x in wells) and abs(p[1]-rack['center_y'])<=tx and abs(boxes[name][0][2]-rack['floor_z'])<=tz
    for k,name in enumerate(order):
        checks[name+'_in_draw_slot_'+str(k+1)]=in_well(name,R,[R['wells_x'][k]])
    for name in logic.config['objects']:
        if name not in order:checks[name+'_left_in_supply_rack']=in_well(name,S,S['wells_x'])
    if len(order)<len(R['wells_x']):
        checks['unused_draw_slots_empty']=not any(in_well(name,R,R['wells_x'][len(order):]) for name in logic.config['objects'])


MEDICAL_EVALUATORS={'overbed':evaluate_overbed,'medication':evaluate_medication,'mayo':evaluate_mayo,'phlebotomy':evaluate_phlebotomy}


def persona_rule_checks(config,persona):
    """Consistency of a persona's structured preferences with its profile and the rule the task encodes."""
    typ=config['task_type'];prefs=persona['preferences'];objects=config['objects'];checks={}
    if typ=='overbed':
        side='patient_'+prefs['usable_hand']
        checks['safety_items_on_usable_hand_side']=prefs['call_button']==side and prefs['phone']==side
        checks['drink_removed_exactly_when_nil_by_mouth']=(prefs['water_cup']=='side_cabinet')==prefs['nil_by_mouth']
    elif typ=='medication':
        checks['tray_holds_only_bottles_and_one_vehicle']=all(objects[n]['shape']=='pill_bottle' for n in prefs['morning_medications']) and objects[prefs['vehicle']]['shape']!='pill_bottle'
    elif typ=='mayo':
        pad=config['layout']['neutral_zones']['pads'][prefs['neutral_zone']];surgeon=config['layout']['surgeon']
        pad_x=(pad['x'][0]+pad['x'][1])/2
        # A surgeon facing -Y has the right hand on -X.
        right_side=pad_x<surgeon['position'][0] if surgeon['faces']=='-Y' else pad_x>surgeon['position'][0]
        checks['neutral_zone_on_stated_dominant_hand_side']=right_side==(prefs['dominant_hand']=='right')
        checks['card_holds_one_sharp_for_the_neutral_zone']=sum(bool(objects[n].get('sharp')) for n in prefs['mayo_instruments'])==1
    elif typ=='phlebotomy':
        order=prefs['draw_order'];ranks=[objects[n]['order_of_draw_rank'] for n in order]
        checks['draw_order_follows_order_of_draw']=all(a<b for a,b in zip(ranks,ranks[1:]))
        first=next(n for n in order if n!='discard_tube')
        needs_discard=prefs['collection_device']=='winged_set' and objects[first]['additive']=='sodium citrate'
        checks['discard_tube_matches_collection_device']=(order[0]=='discard_tube')==needs_discard and order.count('discard_tube')<=1
    return checks
