"""Shared geometric task logic for compact persona environments."""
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
        if persona not in self.personas:raise ValueError('Unknown persona: '+str(persona))
        return {'instruction':self.config['instruction'],'current_user':persona,
                'persona':self.personas[persona],'objects':state,
                'object_semantics':{n:{key:v[key] for key in ('kind','role','category','divider_role','frequently_used','label','frequency_rank','workflow_rank','mass','weight_rank','label_local_normal','pointed_end_local_axis','attached_tool') if key in v}
                                    for n,v in self.config['objects'].items()},
                'observation_source':'simulator_ground_truth; robot sensor streams are not configured'}

    rotation=staticmethod(rotation)

    def evaluate(self,state,persona,require_contacts=True):
        if persona not in self.personas:raise ValueError('Unknown persona: '+str(persona))
        checks={}
        try:
            typ=self.config['task_type']
            boxes={}
            for name,cfg in self.config['objects'].items():
                pose=state[name]; p=pose['position'];r=rotation(pose['orientation_wxyz'])
                if len(p)!=3 or not all(math.isfinite(float(x)) for x in p):raise ValueError('Invalid position')
                sz=cfg['size'];half=[sum(abs(r[i][j])*sz[j]/2 for j in range(3)) for i in range(3)]
                offset=cfg.get('bounds_offset',[0,0,0]);center=[p[i]+sum(r[i][j]*offset[j] for j in range(3)) for i in range(3)]
                boxes[name]=([center[i]-half[i] for i in range(3)],[center[i]+half[i] for i in range(3)])
                if cfg.get('role')!='cooking_utensil' and typ!='tool_pegboard_setup':
                    checks[name+'_upright']=r[2][2]>=.95
            names=list(boxes)
            prefs=self.personas[persona]['preferences']
            if typ not in ('container_stacking','drawer_organizer','tool_pegboard_setup'):
                for i,a in enumerate(names):
                    for b in names[i+1:]:
                        checks[a+'_'+b+'_separate']=edge_distance(boxes[a],boxes[b])>.001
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
            elif typ=='kitchen':
                utensils=('spatula','ladle')
                spices=[name for name,cfg in self.config['objects'].items() if cfg.get('role')=='spice']
                storage=prefs['utensil_storage']
                for name in utensils:
                    p=state[name]['position'];r=rotation(state[name]['orientation_wxyz'])
                    if storage=='holder':
                        checks[name+'_inside_holder']=(abs(p[0]+.20)<.065 and abs(p[1]+.30)<.06
                                                       and abs(boxes[name][0][2]-.80)<.03)
                        checks[name+'_vertical']=r[2][1]>.90
                    else:
                        checks[name+'_inside_drawer']=(abs(p[0])<.20 and abs(p[1]+.68)<.07
                                                       and abs(boxes[name][0][2]-.59)<.03)
                        checks[name+'_horizontal']=r[1][1]>.95 and r[2][2]>.95
                for name in spices:
                    p=state[name]['position']
                    checks[name+'_on_spice_rack']=(.12<p[0]<.68 and abs(p[1]+.13)<.055
                                                  and abs(boxes[name][0][2]-.80)<.025)
                if prefs['spice_order']=='alphabetical':
                    order=sorted(spices,key=lambda n:self.config['objects'][n]['label'].casefold())
                else:
                    order=sorted(spices,key=lambda n:self.config['objects'][n]['frequency_rank'])
                checks['spices_in_preferred_order']=all(state[b]['position'][0]-state[a]['position'][0]>.12
                                                          for a,b in zip(order,order[1:]))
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
            elif typ=='container_stacking':
                stack_cfg=self.config['stacking']
                surface=float(stack_cfg['surface_z'])
                contact_tol=float(stack_cfg['contact_tolerance_m'])
                align_tol=float(stack_cfg['center_alignment_tolerance_m'])
                region=stack_cfg['storage_region']
                masses={name:float(self.config['objects'][name]['mass']) for name in names}
                bases=[]
                supports={}
                unambiguous=True
                for name in names:
                    bb=boxes[name]
                    checks[name+'_inside_storage_region']=(bb[0][0]>=region['min_xy'][0] and bb[1][0]<=region['max_xy'][0]
                                                           and bb[0][1]>=region['min_xy'][1] and bb[1][1]<=region['max_xy'][1])
                    if abs(bb[0][2]-surface)<=contact_tol:
                        bases.append(name)
                        continue
                    candidates=[]
                    for lower in names:
                        if lower==name:continue
                        horizontal=math.dist(state[name]['position'][:2],state[lower]['position'][:2])
                        if abs(bb[0][2]-boxes[lower][1][2])<=contact_tol and horizontal<=align_tol:
                            candidates.append(lower)
                    if len(candidates)==1:
                        supports[name]=candidates[0]
                    else:
                        unambiguous=False
                checks['every_container_has_one_support']=len(bases)+len(supports)==len(names) and unambiguous
                checks['one_container_per_stack_level']=len(set(supports.values()))==len(supports)
                checks['heavier_containers_below_lighter']=all(masses[lower]>masses[upper] for upper,lower in supports.items())

                def root_and_depth(name):
                    seen=set();depth=1;current=name
                    while current in supports:
                        if current in seen:raise ValueError('Cyclic support graph')
                        seen.add(current);current=supports[current];depth+=1
                    if current not in bases:raise ValueError('Stack does not terminate on the table')
                    return current,depth

                stack_members={base:[] for base in bases}
                depths={}
                for name in names:
                    root,depth=root_and_depth(name)
                    stack_members.setdefault(root,[]).append(name)
                    depths[name]=depth
                checks['all_four_containers_stacked']=sum(map(len,stack_members.values()))==4
                if prefs['layout']=='two_low_stacks':
                    sizes=sorted(map(len,stack_members.values()))
                    checks['two_stacks_of_two']=len(bases)==2 and sizes==[2,2]
                    checks['no_stack_above_two']=max(depths.values(),default=0)<=2
                    checks['stacks_safely_separated']=(len(bases)==2 and
                        math.dist(state[bases[0]]['position'][:2],state[bases[1]]['position'][:2])>=stack_cfg['minimum_stack_separation_m'])
                elif prefs['layout']=='one_compact_stack':
                    checks['one_vertical_stack_of_four']=len(bases)==1 and list(map(len,stack_members.values()))==[4] and max(depths.values(),default=0)==4
                    if bases:
                        base_xy=state[bases[0]]['position'][:2]
                        checks['compact_vertical_alignment']=all(math.dist(state[name]['position'][:2],base_xy)<=align_tol for name in names)
                    else:
                        checks['compact_vertical_alignment']=False
                    for name in names:
                        r=rotation(state[name]['orientation_wxyz'])
                        checks[name+'_label_faces_user']=r[1][1]>=stack_cfg['label_facing_min_cosine']
                else:raise ValueError('Unknown container stacking layout')
            elif typ=='drawer_organizer':
                drawer=self.config['drawer']
                floor=float(drawer['floor_z'])
                tol=float(drawer['placement_tolerance_m'])
                inner=drawer['inner_bounds_xy']
                dividers=[name for name in names if self.config['objects'][name].get('role')=='divider']
                items=[name for name in names if self.config['objects'][name].get('role')=='drawer_item']
                for name in names:
                    bb=boxes[name]
                    checks[name+'_inside_drawer']=(bb[0][0]>=inner['min'][0]-tol and bb[1][0]<=inner['max'][0]+tol
                                                    and bb[0][1]>=inner['min'][1]-tol and bb[1][1]<=inner['max'][1]+tol)
                    checks[name+'_on_drawer_floor']=abs(bb[0][2]-floor)<=tol
                y_aligned=[]
                x_aligned=[]
                for name in dividers:
                    r=rotation(state[name]['orientation_wxyz'])
                    y_aligned.append(name) if abs(r[1][1])>=.95 else None
                    x_aligned.append(name) if abs(r[0][1])>=.95 else None
                layout=prefs['divider_layout']
                if layout=='parallel':
                    checks['three_parallel_dividers']=len(y_aligned)==3 and not x_aligned
                    ordered=sorted(dividers,key=lambda name:state[name]['position'][0])
                    xs=[state[name]['position'][0] for name in ordered]
                    checks['parallel_dividers_spaced']=all(b-a>=drawer['minimum_divider_spacing_m'] for a,b in zip(xs,xs[1:]))
                    checks['parallel_dividers_centered_lengthwise']=all(abs(state[name]['position'][1]-drawer['center_y'])<=tol for name in dividers)
                    def section(name):
                        x=state[name]['position'][0]
                        return sum(x>boundary for boundary in xs)
                    category_sections={}
                    for name in items:
                        category=self.config['objects'][name]['category']
                        category_sections.setdefault(category,set()).add(section(name))
                    checks['similar_items_share_compartments']=all(len(value)==1 for value in category_sections.values())
                    checks['categories_use_separate_compartments']=len({next(iter(value)) for value in category_sections.values() if value})==len(category_sections)
                elif layout=='crossed':
                    checks['one_lengthwise_two_crosswise_dividers']=len(y_aligned)==1 and len(x_aligned)==2
                    if len(y_aligned)==1 and len(x_aligned)==2:
                        spine_x=state[y_aligned[0]]['position'][0]
                        cross_y=sorted(state[name]['position'][1] for name in x_aligned)
                        checks['crossed_dividers_centered']=(abs(spine_x-drawer['center_x'])<=tol and
                            all(abs(state[name]['position'][0]-drawer['center_x'])<=tol for name in x_aligned) and
                            all(abs(state[name]['position'][1]-drawer['center_y'])<=drawer['cross_offset_m']+tol for name in x_aligned))
                        checks['cross_dividers_separated']=cross_y[1]-cross_y[0]>=drawer['minimum_cross_spacing_m']
                        cells=set()
                        for name in items:
                            x,y=state[name]['position'][:2]
                            column=0 if x<spine_x else 1
                            row=0 if y<cross_y[0] else (1 if y<cross_y[1] else 2)
                            cells.add((column,row))
                        checks['each_item_has_own_compartment']=len(cells)==len(items)==6
                    else:
                        checks['crossed_dividers_centered']=False
                        checks['cross_dividers_separated']=False
                        checks['each_item_has_own_compartment']=False
                else:raise ValueError('Unknown drawer divider layout')
            elif typ=='serving_tray_loading':
                tray=self.config['tray']
                surface=float(tray['surface_z'])
                tol=float(tray['placement_tolerance_m'])
                center=[float(v) for v in tray['center_xy']]
                region=tray['inner_bounds_xy']
                for name in names:
                    bb=boxes[name]
                    checks[name+'_inside_tray']=(bb[0][0]>=region['min'][0]-tol and bb[1][0]<=region['max'][0]+tol
                                                and bb[0][1]>=region['min'][1]-tol and bb[1][1]<=region['max'][1]+tol)
                    checks[name+'_on_tray_surface']=abs(bb[0][2]-surface)<=tol
                layout=prefs['layout']
                if layout=='balanced':
                    total_mass=sum(float(self.config['objects'][name]['mass']) for name in names)
                    com=[sum(float(self.config['objects'][name]['mass'])*float(state[name]['position'][axis]) for name in names)/total_mass
                         for axis in (0,1)]
                    checks['center_of_mass_near_tray_center']=math.dist(com,center)<=tray['balanced_com_tolerance_m']
                    for name in tray['heavy_objects']:
                        checks[name+'_near_center']=math.dist(state[name]['position'][:2],center)<=tray['heavy_center_radius_m']
                    xs=[state[name]['position'][0] for name in names]
                    ys=[state[name]['position'][1] for name in names]
                    checks['objects_distributed_around_center']=(min(xs)<center[0]<max(xs) and
                        max(xs)-min(xs)>=tray['minimum_balanced_span_xy'][0] and
                        max(ys)-min(ys)>=tray['minimum_balanced_span_xy'][1])
                elif layout=='front_access':
                    frequent=[name for name in names if self.config['objects'][name].get('frequently_used')]
                    other=[name for name in names if name not in frequent]
                    checks['cup_and_snack_near_front']=(set(frequent)=={'cup','snack_container'} and
                        all(state[name]['position'][1]<=tray['front_zone_max_y'] for name in frequent))
                    checks['frequent_items_closer_than_others']=max(state[name]['position'][1] for name in frequent)+tray['front_access_margin_m']<=min(state[name]['position'][1] for name in other)
                    for i,a in enumerate(names):
                        for b in names[i+1:]:
                            checks[a+'_'+b+'_easy_retrieval_spacing']=edge_distance(boxes[a],boxes[b])>=tray['easy_retrieval_spacing_m']
                else:raise ValueError('Unknown serving tray layout')
            elif typ=='tool_pegboard_setup':
                board=self.config['pegboard']
                bounds=board['bounds_xz']
                tol=float(board['placement_tolerance_m'])
                hooks=[name for name in names if self.config['objects'][name].get('role')=='hook']
                tools=[name for name in names if self.config['objects'][name].get('role')=='tool']
                for name in hooks:
                    p=state[name]['position']
                    checks[name+'_installed_on_board']=(bounds['min'][0]-tol<=p[0]<=bounds['max'][0]+tol and
                        bounds['min'][1]-tol<=p[2]<=bounds['max'][1]+tol and
                        abs(p[1]-board['hook_plane_y'])<=tol)
                for name in tools:
                    p=state[name]['position'];bb=boxes[name];r=rotation(state[name]['orientation_wxyz'])
                    checks[name+'_inside_board_edges']=(bb[0][0]>=bounds['min'][0]-tol and bb[1][0]<=bounds['max'][0]+tol and
                        bb[0][2]>=bounds['min'][1]-tol and bb[1][2]<=bounds['max'][1]+tol)
                    checks[name+'_parallel_to_board']=abs(r[1][1])>=.95 and abs(p[1]-board['tool_plane_y'])<=tol
                matched=[]
                for hook in hooks:
                    tool=self.config['objects'][hook]['attached_tool']
                    hp=state[hook]['position'];tp=state[tool]['position'];top=boxes[tool][1][2]
                    ok=(abs(hp[0]-tp[0])<=board['hook_alignment_tolerance_m'] and
                        -tol<=hp[2]-top<=board['hook_height_offset_max_m'] and
                        abs(hp[1]-tp[1])<=board['hook_depth_tolerance_m'])
                    checks[tool+'_hung_on_matching_hook']=ok
                    matched.append(tool)
                checks['one_unique_hook_per_tool']=len(set(matched))==len(matched)==len(tools)

                def planar_clearance(a,b):
                    x_gap=max(boxes[a][0][0]-boxes[b][1][0],boxes[b][0][0]-boxes[a][1][0],0)
                    z_gap=max(boxes[a][0][2]-boxes[b][1][2],boxes[b][0][2]-boxes[a][1][2],0)
                    return math.hypot(x_gap,z_gap)

                pair_clearances={(a,b):planar_clearance(a,b) for i,a in enumerate(tools) for b in tools[i+1:]}
                checks['tools_do_not_overlap']=all(value>0 for value in pair_clearances.values())
                layout=prefs['layout']
                if layout=='workflow':
                    order=list(prefs['workflow_order'])
                    checks['workflow_order_covers_all_tools']=len(order)==len(tools) and set(order)==set(tools)
                    checks['predefined_workflow_order']=all(state[b]['position'][0]-state[a]['position'][0]>=board['workflow_min_spacing_m']
                                                           for a,b in zip(order,order[1:]))
                    frequent=[name for name in tools if self.config['objects'][name].get('frequently_used')]
                    checks['frequent_tools_on_dominant_side']=all(state[name]['position'][0]>=board['dominant_side_min_x'] for name in frequent)
                elif layout=='safety':
                    for heavier in tools:
                        for lighter in tools:
                            if self.config['objects'][heavier]['mass']>self.config['objects'][lighter]['mass']:
                                checks[heavier+'_below_'+lighter]=state[heavier]['position'][2]+board['mass_order_min_gap_m']<=state[lighter]['position'][2]
                    for name in tools:
                        axis=self.config['objects'][name].get('pointed_end_local_axis')
                        if axis is None:continue
                        r=rotation(state[name]['orientation_wxyz'])
                        world_axis=[sum(r[i][j]*axis[j] for j in range(3)) for i in range(3)]
                        length=max(self.config['objects'][name]['size'])/2
                        tip=[state[name]['position'][i]+world_axis[i]*length for i in range(3)]
                        checks[name+'_sharp_end_away_from_user']=-world_axis[1]<=board['sharp_user_max_cosine']
                        checks[name+'_sharp_end_inside_board']=(bounds['min'][0]<=tip[0]<=bounds['max'][0] and
                                                               bounds['min'][1]<=tip[2]<=bounds['max'][1])
                elif layout=='compact':
                    min_x=min(boxes[name][0][0] for name in tools);max_x=max(boxes[name][1][0] for name in tools)
                    min_z=min(boxes[name][0][2] for name in tools);max_z=max(boxes[name][1][2] for name in tools)
                    checks['compact_area_width']=max_x-min_x<=board['compact_max_width_m']
                    checks['compact_area_height']=max_z-min_z<=board['compact_max_height_m']
                    checks['independent_removal_clearance']=all(value>=board['independent_clearance_m'] for value in pair_clearances.values())
                else:raise ValueError('Unknown pegboard layout')
            else:raise ValueError('Unknown task type')
        except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
            return {'success':False,'checks':{'valid_state':False},'error':str(exc),
                    'metrics':{'progress':0.0}}
        return {'success':bool(checks) and all(checks.values()),'persona':persona,'checks':checks,
                'metrics':{'progress':sum(bool(value) for value in checks.values())/len(checks) if checks else 0.0},
                'evaluation_scope':'geometric placement and orientation; runtime adds settling check'}
