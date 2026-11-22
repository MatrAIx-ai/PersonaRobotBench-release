"""Measured-history scoring. Synthetic fixtures are never execution evidence."""
import copy,json,math
from pathlib import Path
from scripts.task_kit import TaskLogic,rotation


def dist(a,b):return math.dist(a,b)
def angle(q):return math.acos(max(-1,min(1,rotation(q)[2][2])))
def wrap(a):return math.atan2(math.sin(a),math.cos(a))
def near(a,b,tol=.023):return dist(a,b)<=tol

class InteractionLogic(TaskLogic):
    def make_observation(self,state,persona):
        if persona not in self.personas:raise ValueError('Unknown persona')
        # Authored observations of previous accepted demonstrations. No private ID/target in policy input.
        return dict(instruction=self.config['instruction'],objects=copy.deepcopy(state),
                    evidence={'type':'structured_history','history':copy.deepcopy(self.personas[persona]['history'])},
                    semantics=self.config['description'],observation_source='measured simulator state; authored history')

    def score_trace(self,trace,contacts,persona):
        if persona not in self.personas:raise ValueError('Unknown persona')
        result={p:self._evaluate(trace,contacts,p) for p in self.personas}
        current=result[persona];progress=max(v['progress'] for v in result.values())
        return dict(success=current['success'],persona_success=current['success'],
                    task_success=any(v['success'] for v in result.values()),progress=progress,metrics={'progress':progress},
                    checks=current['checks'],persona=persona,per_persona={p:v['success'] for p,v in result.items()},
                    validation_scope='Measured task environment; no trained-policy performance claim')

    def _evaluate(self,trace,contacts,persona):
        c=self.config;p=c['profiles'][persona];kind=c['kind'];dt=c['physics_dt']
        checks={};milestones=[]
        def fail():return dict(success=False,progress=0.,checks=checks)
        checks['recorded_history']=len(trace)>=61
        if not checks['recorded_history']:return fail()
        states=[s['state'] for s in trace];end=states[-1];times=[s['time_s'] for s in trace]
        checks['physics_clock']=abs(times[0])<1e-8 and all(abs((b-a)-dt)<1e-5 for a,b in zip(times,times[1:]))
        checks['finite_states']=all(math.isfinite(v) for s in states for o in s.values() for k,v in self._numbers(o))
        if not all(checks.values()):return fail()
        body={n:o.get('link_path',o.get('prim_path')) for n,o in {**c['objects'],**c.get('fixtures',{})}.items()}
        def match(a,b):return a==b or a.startswith(b+'/')
        def robot_events(n):return [e for e in contacts if e.get('impulse_Ns',0)>1e-8 and any(a.startswith('/World/Robot/') for a in e['actors']) and any(match(a,body[n]) for a in e['actors'])]
        def pair_events(a,b):return [e for e in contacts if e.get('impulse_Ns',0)>1e-8 and any(match(x,a) for x in e['actors']) and any(match(x,b) for x in e['actors'])]
        def q(n,s=end):return s[n]['joint_position']
        def xyz(n,s=end):return s[n]['position']
        def qr(n,target,tol=.08):return abs(q(n)-target)<=tol
        def touched(names):return all(robot_events(n) for n in names)
        # Reject sparse or oversized state jumps even if a final pose looks correct.
        checks['continuous_motion']=all(dist(a[n]['position'],b[n]['position'])<.12 for a,b in zip(states,states[1:]) for n in c['objects'])
        checks['settled']=all(math.sqrt(sum(x*x for x in o.get('linear_velocity',[0,0,0])))<.025 and math.sqrt(sum(x*x for x in o.get('angular_velocity',[0,0,0])))<.15 for s in states[-30:] for o in s.values())
        checks['robot_disengaged']=not any(e['time_s']>times[-1]-.20 for n in body for e in robot_events(n))
        required=[]
        if kind=='album':
            count=p['count'];required=[f'leaf{i}' for i in range(count)]
            milestones=[qr(f'leaf{i}',-math.pi) for i in range(count)]
            checks['later_pages_untouched']=all(abs(q(f'leaf{i}',s))<.12 for s in states for i in range(count,3))
            first=[next((j for j,s in enumerate(states) if q(f'leaf{i}',s)<-.35),None) for i in range(count)]
            checks['turn_in_order']=None not in first and first==sorted(first) and len(set(first))==count
        elif kind=='privacy':
            required=['cover',*p['private']]
            milestones=[qr('cover',-math.pi/2)]+[qr(n,.3 if n in p['private'] else 0,.014) for n in ('address','account')]
            checks['never_exposed_private_field']=all(abs(q('cover',s))<=.55 or all(abs(q(n,s)-.3)<.014 for n in p['private']) for s in states)
            checks['public_fields_not_masked']=all(abs(q(n,s))<.016 for s in states for n in ('address','account') if n not in p['private'])
        elif kind=='strategy':
            required=['rook']+(['opponent'] if p['capture'] else [])
            milestones=[near(xyz('rook'),[*p['square'],.772]),near(xyz('opponent'),[.4,.23,.762] if p['capture'] else [.16,0,.762])]
            checks['one_legal_orthogonal_destination']=(p['square'][0]==0) != (p['square'][1]==0)
            checks['unselected_opponent_preserved']=p['capture'] or all(near(xyz('opponent',s),[.16,0,.762],.012) for s in states)
            checks['capture_space_cleared_first']=not p['capture'] or all(not near(xyz('rook',s),[.16,0,.772],.05) or dist(xyz('opponent',s)[:2],[.16,0])>.065 for s in states)
        elif kind=='domino':
            names=[f'd{p["lane"]}_{i}' for i in range(5)];required=[names[0]]
            milestones=[angle(end[n]['orientation_wxyz'])>1.1 for n in names]
            checks['other_lanes_upright']=all(angle(s[n]['orientation_wxyz'])<.18 for s in states for n in c['objects'] if n not in names)
            checks['no_downstream_robot_touch']=not any(robot_events(n) for n in c['objects'] if n!=names[0])
            first=[next((i for i,s in enumerate(states) if angle(s[n]['orientation_wxyz'])>.45),None) for n in names]
            checks['ordered_falls']=None not in first and all(a<b for a,b in zip(first,first[1:]))
            checks['physical_cascade']=all(pair_events(body[a],body[b]) for a,b in zip(names,names[1:]))
        elif kind=='marble':
            required=['release']+(['deflector'] if p['deflector'] else [])
            milestones=[near(xyz('marble'),[p['cup'],.29,.737],.055),qr('release',.08,.015),qr('deflector',p['deflector'])]
            checks['marble_not_touched_by_robot']=not robot_events('marble')
            first=next((i for i,s in enumerate(states) if q('release',s)>.03),None)
            checks['route_set_before_release']=first is not None and all(abs(q('deflector',s)-p['deflector'])<.08 for s in states[max(0,first-12):first+1])
        elif kind=='seeds':
            required=list(c['objects']);centers=[c['cells'][i] for i in p['cells']]
            matches=[[n for n in c['objects'] if near(xyz(n),center,.023)] for center in centers]
            milestones=[len(x)==1 for x in matches]
            checks['six_unique_sown_seeds']=len({n for row in matches for n in row})==6 and all(len(row)==1 for row in matches)
            checks['no_seed_collision_overlap']=all(dist(xyz(a),xyz(b))>.017 for i,a in enumerate(required) for b in required[i+1:])
        elif kind=='case':
            required=['lid',*p['bolts']]
            milestones=[qr('lid',0)]+[qr(n,.055 if n in p['bolts'] else 0,.01) for n in ('left','right')]
            checks['lid_closed_before_locking']=all(abs(q('lid',s))<.10 or all(q(n,s)<.012 for n in ('left','right')) for s in states)
            checks['unused_bolt_preserved']=all(q(n,s)<.012 for s in states for n in ('left','right') if n not in p['bolts'])
            checks['payload_contained']=all(abs(xyz('payload',s)[0])<.15 and abs(xyz('payload',s)[1])<.10 and .745<xyz('payload',s)[2]<.79 for s in states)
        elif kind=='winding':
            required=['crank'];angles=[q('crank',s) for s in states]
            delta=[wrap(b-a) for a,b in zip(angles,angles[1:])];travel=sum(delta)
            checks['no_unwinding']=sum(-min(0,d) for d in delta)<.10
            checks['no_angular_teleport']=all(abs(d)<.15 for d in delta)
            checks['indexed_finish']=abs(wrap(angles[-1]))<.10
            milestones=[abs(travel-2*math.pi*p['turns'])<.12]
        elif kind=='bank':
            required=['puck'];events=robot_events('puck')
            target=pair_events(body['puck'],c['target_wall'])
            side={n:pair_events(body['puck'],'/World/'+n) for n in ('Left','Right')}
            relevant=events+target+side['Left']+side['Right']
            checks['contact_clock']=all(math.isfinite(e['time_s']) and 0<=e['time_s']<=times[-1]+1e-8 and math.isfinite(e['impulse_Ns']) for e in relevant)
            first=min((e['time_s'] for e in target),default=float('inf'))
            milestones=[bool(target) and checks['contact_clock']]
            checks['one_brief_strike']=bool(events) and max(e['time_s'] for e in events)-min(e['time_s'] for e in events)<.25
            checks['strike_before_target']=bool(events) and bool(target) and max(e['time_s'] for e in events)<first
            # A corner contact at the target tick is not an unambiguous bank.
            hits={n:[e for e in es if e['time_s']<=first] for n,es in side.items()}
            checks['required_bank']=not any(hits.values()) if p['wall'] is None else any(e['time_s']<first for e in hits[p['wall']]) and not hits['Right' if p['wall']=='Left' else 'Left']
            checks['bank_after_strike']=bool(events) and all(e['time_s']>max(x['time_s'] for x in events) for es in hits.values() for e in es)
            checks['puck_on_rink']=abs(xyz('puck')[0])<.45 and abs(xyz('puck')[1])<.37 and abs(xyz('puck')[2]-.752)<.02
        elif kind=='balance':
            required=[p['move']]
            def local(n,s):
                a=q('beam',s);x,y,z=xyz(n,s);z-=c['fixtures']['beam']['link_initial_position'][2];return [x*math.cos(a)-z*math.sin(a),y,x*math.sin(a)+z*math.cos(a)]
            supported={n:c['fixtures']['beam']['size'][2]/2+c['objects'][n]['size'][2]/2 for n in ('heavy','light')}
            milestones=[abs(q('beam'))<.035]+[near(local(n,end),[p[n],0,supported[n]],.018) for n in ('heavy','light')]
            keep='light' if p['move']=='heavy' else 'heavy';initial=.20 if keep=='light' else .10
            checks['preferred_ornament_preserved']=all(abs(local(keep,s)[0]-initial)<.016 for s in states)
            checks['both_weights_supported']=all(abs(local(n,end)[2]-supported[n])<.015 for n in ('heavy','light'))
        checks['required_robot_contacts']=touched(required)
        checks['preferred_result']=bool(milestones) and all(milestones)
        valid_progress=checks['physics_clock'] and checks['finite_states'] and checks['continuous_motion']
        return dict(success=all(checks.values()),checks=checks,progress=sum(milestones)/max(1,len(milestones)) if valid_progress else 0.)

    @staticmethod
    def _numbers(o):
        for k,v in o.items():
            if isinstance(v,(float,int)):yield k,float(v)
            elif isinstance(v,(list,tuple)):
                for x in v:
                    if isinstance(x,(float,int)):yield k,float(x)
