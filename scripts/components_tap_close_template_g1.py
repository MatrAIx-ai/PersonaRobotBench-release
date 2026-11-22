"""Own-source closing tap orchestration over unchanged private521 mechanics."""
import json
from pathlib import Path
import traceback

import components_tap521_g1_astra as shared
import native_tap_close_source_equivalence as eq


def main():
    args=shared.parser(eq.TARGETS).parse_args();job=Path(__file__).resolve().parents[1]
    prepared,qualification=eq.verify_before_app(job,args.clip);source=eq.source_for(args.clip)
    if args.candidate.resolve()!=job/'candidate' or args.qualification.resolve()!=job/'native_tap521_qualification.json':
        raise ValueError('Qualified candidate/manifest path differs')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    core=eq.load_mechanics_core(job);env=app=planner=None
    report=dict(clip_id=args.clip,source_clip_id=args.clip,mechanics_template_clip_id=521,native_family=eq.FAMILY,
        source_sample=source,status='FAILED',scope=prepared['scope'],parameters={k:str(v)if isinstance(v,Path)else v for k,v in vars(args).items()},
        persona_evaluation_scope='task_only_no_persona_checker',source_persona_evaluation='N/A',
        persona_checker=dict(outcome='N/A',reason='No source-persona checker'),source_motion_status='NOT_RECONSTRUCTED',
        reference_actions_supplied=False,qualification_sha256=shared.sha(args.qualification),model_budget=shared.BUDGET,
        termination_contract=shared.TERMINATION,source_adapter_sha256=eq.implementation_hashes(job),
        object_pose_updates_after_reset=0,external_object_forces=0,robot_object_constraints=0,
        particle_pose_updates_after_reset=0,particle_creation_or_deletion_after_reset=0)
    try:
        from isaacsim import SimulationApp
        app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=0,physics_gpu=0,limit_cpu_threads=8,
            create_new_stage=False,extra_args=['--/app/vulkan=true','--/renderer/multiGpu/enabled=false','--/renderer/asyncInit=false']))
        import omni.usd
        from b01_physics import write
        from v2d_autonomous_policy import AutonomousPlanner,run_loop
        from component_source_context import attach_context,load_context
        scene,physical=core.build(args)
        if physical['source_sample']!=shared.SOURCE or physical['config']!=qualification['original_config']:
            raise ValueError('Private521 source/checker mismatch')
        public=eq.bind_spec(physical,source,job)
        omni.usd.get_context().open_stage(str(args.out/'initial.usda'))
        for _ in range(8):app.update()
        cls=eq.environment_class(shared.model_environment(core),public);env=cls.__new__(cls);cls.__init__(env,args,physical,scene)
        public.update(tracked_paths=list(env.bodies.prim_paths),joint_names=env.names)
        write(args.out/'scene.json',public)
        task=attach_context(eq.task_contract(shared,env,public),load_context(job,args.clip))
        planner=AutonomousPlanner(args.planner_spool,task,shared.action_schema(),max_decisions=4)
        report['loop']=run_loop(env,planner,max_actions=16,max_sim_seconds=shared.BUDGET['action_deadline_step']/240.-1.,
            terminal_check=lambda:shared.terminal_evidence(env))
        env.move(env.command,1.,'completion_window');report.update(status='EXECUTED',termination_reason=report['loop']['status'])
    except BaseException as exc:
        report.update(error=repr(exc),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:shared.finalize(args,env,planner,app,report,core)
    return 1 if report.get('error')or report['status']!='EXECUTED'else 0


if __name__=='__main__':raise SystemExit(main())
