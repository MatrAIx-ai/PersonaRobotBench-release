"""History persistence and benchmark hooks for the whiteboard reset package."""
import copy
import importlib
import json
import numpy as np

# Layout randomization stream. Kept at the value used when seeds 100-109 were
# physics-checked (then numbered task 135) so each seed reproduces that layout.
LAYOUT_STREAM=135


def namespace(folder):
    native=importlib.import_module('tasks.'+folder+'.task_logic'); key=f'native/{folder}/trace_json'
    benchmark_config=copy.deepcopy(native.CONFIG)
    def evaluate(state,persona,require_contacts=False):
        if require_contacts and state.get('_synthetic_fixture'):
            return native.evaluate([],persona)
        if not require_contacts and '_geometry_episode' in state:
            from .geometry_check import evaluate_geometry
            return evaluate_geometry(native, state['_geometry_episode'], persona)
        kwargs={}
        if '_layout_seed' in state:
            kwargs['reset_state']=seeded_initial_state(state['_layout_seed'])
        return native.evaluate(state.get('_native_history',[]),persona,**kwargs)
    def record_episode_evidence(episode,trace,*,synthetic=False):
        episode.arrays[key]=np.frombuffer(json.dumps(trace,allow_nan=False).encode(),dtype=np.uint8).copy()
        episode.meta['native_evidence']={'array':key,'synthetic_fixture':synthetic}
    def with_evidence(state,episode):
        state=copy.deepcopy(state); state.pop('_native_history',None); state.pop('_synthetic_fixture',None)
        state.pop('_geometry_episode',None)
        state.pop('_layout_seed',None)
        if 'seed' in episode.meta and not episode.meta.get('native_evidence',{}).get('synthetic_fixture'):
            state['_layout_seed']=int(episode.meta['seed'])
        if (episode.meta.get('physics') is False and episode.meta.get('backend')=='kinematic'
                and key not in episode.arrays):
            state['_geometry_episode']=episode
            return state
        data=episode.arrays.get(key)
        try:
            if not isinstance(data,np.ndarray) or data.dtype!=np.uint8 or data.ndim!=1: raise ValueError('invalid trace array')
            trace=json.loads(data.tobytes().decode())
        except (ValueError,UnicodeError): trace=[]
        if (not isinstance(trace,list) or not trace or not len(episode.time)
                or not isinstance(trace[-1],dict)
                or trace[-1].get('time_s',-1) < float(episode.time[-1])-native.CRITERIA['max_sample_gap_s']):
            trace=[]
        state['_native_history']=trace
        state['_synthetic_fixture']=bool(episode.meta.get('evaluation_fixture') or episode.meta.get('native_evidence',{}).get('synthetic_fixture'))
        return state
    def reference_state(persona):
        from .fixtures import history
        state=native.reference_state(persona)
        state.update(_native_history=history(native.ROOT,persona),_synthetic_fixture=True)
        return state
    def make_observation(state,persona):
        return {'instruction':native.CONFIG['instruction'],'current_user':persona,
                'persona':copy.deepcopy(native.PERSONAS[persona]),
                'objects':{n:copy.deepcopy(state[n]) for n in native.CONFIG['objects']}}
    def reference_episode(persona,seed=0,record_hz=30.):
        from persona_robot_bench.episode import Episode
        from .fixtures import history
        trace=history(native.ROOT,persona)
        arrays={'time':np.array([s['time_s'] for s in trace])}
        for n in native.CONFIG['objects']:
            arrays[f'objects/{n}/pose']=np.array([s['objects'][n]['position']+s['objects'][n]['orientation_wxyz'] for s in trace])
        meta={'episode_id':f'{folder}-{persona}-fixture-s{seed:04d}','task':folder,'persona':persona,
              'seed':seed,'physics':False,'scope':'geometry_only','evaluation_fixture':True,
              'synthetic_fixture':True,'object_names':list(native.CONFIG['objects']),'fixture_names':[],
              'initial_state':native.initial_state(),'final_state':native.reference_state(persona),
              'conditioning':'structured','track':'kinematic','policy':'package_reference','record_hz':20.}
        episode=Episode(meta,arrays);record_episode_evidence(episode,trace,synthetic=True)
        return episode
    def replay_visual_state(episode,row):
        data=episode.arrays.get(key)
        if data is None: return {}
        trace=json.loads(data.tobytes().decode())
        t=float(episode.time[row])
        sample=next((s for s in reversed(trace) if s['time_s']<=t+1e-9),trace[0])
        return copy.deepcopy(sample.get('opacity',{}))
    def restore_replay_visual_state(adapter,values):
        adapter.coverage.values=copy.deepcopy(values)
        adapter._display_marks()
    def planner_context(env=None):
        context={name:copy.deepcopy(native.CONFIG[name]) for name in ('arrangements','mark_cells','routes','posts') if name in native.CONFIG}
        context['history_scoring']='Final poses alone cannot establish success. Measured 120 Hz contact history is required.'
        context['wipe_region']='Moves the eraser through one named region using assisted grasp/base and joint targets. Checks measured contact-driven erasure; ends holding the eraser. Place it back in holder and finish_if_success.'
        if env is not None and env.backend.physics:
            context['measured_mark_opacity']=copy.deepcopy(env.backend.adapter.coverage.values)
        return context
    def seeded_initial_state(seed):
        state=native.initial_state()
        if seed:
            rng=np.random.default_rng([LAYOUT_STREAM,int(seed)])
            delta=rng.uniform(-.015,.015,2)
            for pose in state.values():
                pose['position'][:2]=(np.asarray(pose['position'][:2])+delta).tolist()
        return state
    def expert_plan(persona):
        keep=native.CONFIG['arrangements'][persona]
        return ([{'skill':'wipe_region','region':n} for n in native.CONFIG['mark_cells'] if n not in (keep,'header')]
                +[{'skill':'place','object':'eraser',**native.reference_state(persona)['eraser'],'yaw_options_deg':[0],'speed_mps':.12}])
    def isaac_adapter(persona='A'):
        from .benchmark_runtime import BenchmarkTask
        return BenchmarkTask(folder,persona)
    from .native_control import wipe_region
    return dict(planner_context=planner_context,skill_handlers={'wipe_region':wipe_region},CONFIG=benchmark_config,PERSONAS=native.PERSONAS,read_config=native.read_config,
                initial_state=native.initial_state,seeded_initial_state=seeded_initial_state,
                reference_state=reference_state,evaluate=evaluate,make_observation=make_observation,
                record_episode_evidence=record_episode_evidence,with_evidence=with_evidence,TRACE_ARRAY=key,
                expert_plan=expert_plan,isaac_adapter=isaac_adapter,reference_episode=reference_episode,
                replay_visual_state=replay_visual_state,restore_replay_visual_state=restore_replay_visual_state,
                BENCHMARK_SETTLE_STEPS=0)
