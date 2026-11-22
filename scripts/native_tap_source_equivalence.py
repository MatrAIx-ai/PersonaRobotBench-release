"""Exact own-source tap templates over immutable qualified507 physics; no outcome transfer."""
import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import native_tap507_qualification as anchor

SOURCE_IDS={508:('P03_23_0','P03'),523:('P01_11_39','P01'),538:('P03_23_35','P03'),
    557:('P18_04_1','P18'),558:('P18_06_19','P18'),577:('P22_03_5','P22'),578:('P22_02_51','P22'),
    597:('P30_09_3','P30'),598:('P30_08_8','P30'),599:('P30_07_1','P30')}
TARGETS=tuple(SOURCE_IDS)
FAMILY='native_tap_explicit_template'
SCHEMA='native_tap_source_equivalence.v1'
HELPERS=('native_tap_source_equivalence.py','components_tap_template_g1.py','native_tap_source_probe.py')


def source_for(number):
    if type(number)is not int or number not in TARGETS:raise ValueError('Unreviewed native tap source')
    sample,user=SOURCE_IDS[number]
    return dict(number=number,dataset='epic_kitchens',sample_id=sample,key='epic_kitchens/'+sample,action='turn-on tap',user_id=user,playback=None)


def validate_catalog(source,root):
    root=Path(root)
    if source!=source_for(source.get('number')):raise ValueError('Tap source identity differs')
    matches=[r for r in anchor.read(root/'motion_player/index.json')['samples']if r['number']==source['number']]
    if matches!=[source]:raise ValueError('Tap source catalog differs')
    relative='success_check/configs/task_configs/epic_kitchens/'+source['sample_id']+'.json'
    config=anchor.read(root/relative)
    original=anchor.read(root/'success_check/configs/task_configs/epic_kitchens/P01_13_14.json')
    if config.get('sample')!={k:source[k]for k in ('dataset','sample_id')}or {k:v for k,v in config.items()if k!='sample'}!={k:v for k,v in original.items()if k!='sample'}:
        raise ValueError('Tap target original checker differs from507')
    return relative,config


def bind_spec(original,source,root):
    """Change authoritative source/checker metadata after the unchanged507 SDK build."""
    relative,config=validate_catalog(source,root)
    if original.get('number')!=507 or original.get('source_sample')!=anchor.SOURCE:
        raise ValueError('Unexpected tap mechanics template')
    if {k:v for k,v in original['config'].items()if k!='sample'}!={k:v for k,v in config.items()if k!='sample'}:
        raise ValueError('Native built checker differs')
    value=copy.deepcopy(original)
    value.update(number=source['number'],source_clip_id=source['number'],source_sample=source,config=config,
        mechanics_template_clip_id=507,native_family=FAMILY,criteria_origin=str(Path(root)/relative))
    return value


def normalize(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:normalize(v)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [normalize(v)for v in value]
    return value


def constructor_signature(spec):
    """Run original builder bytecode against private recorders, never the SDK."""
    import b01_tap,b01_particles
    class Recorder:
        def __init__(self):self.calls=[]
        def cartesian(self,origin):self.calls.append(['cartesian',normalize(origin)]);return '/World/Robot/Z'
        def shape(self,*args,**kwargs):self.calls.append(['shape',normalize(args),normalize(kwargs)])
    scene=Recorder();particles=[];original=b01_tap.add_particles
    def capture(scene_arg,spec_arg,*args,**kwargs):
        bound=inspect.signature(b01_particles.add_particles).bind(scene_arg,spec_arg,*args,**kwargs);bound.apply_defaults()
        values=dict(bound.arguments);points=np.asarray(values.pop('points'));values.pop('scene');values.pop('spec')
        particles.append(dict(parameters=normalize(values),count=len(points),float64_sha256=hashlib.sha256(points.astype(np.float64).tobytes()).hexdigest(),float32_sha256=hashlib.sha256(points.astype(np.float32).tobytes()).hexdigest()))
    fn=types.FunctionType(b01_tap.build.__code__,{**b01_tap.build.__globals__,'add_particles':capture},name='record_original_build')
    fn(scene,spec)
    if b01_tap.add_particles is not original or len(particles)!=1:raise ValueError('Original physics globals changed')
    ignored={'number','source_sample','config','source_clip_id','mechanics_template_clip_id','native_family','criteria_origin'}
    return dict(rigid_calls=scene.calls,particles=particles[0],mechanics={k:normalize(v)for k,v in spec.items()if k not in ignored},criteria={k:v for k,v in spec['config'].items()if k!='sample'})


def simulation_command(number):
    command=anchor.simulation_command();command[1]='scripts/components_tap_template_g1.py';command[command.index('--clip')+1]=str(number);return command


def implementation_hashes(job):
    return {name:anchor.sha(Path(job)/'scripts'/name)for name in HELPERS}


def load_mechanics_core(job):
    """Import untouched native modules from a separate immutable507 input view."""
    from components_tap507_g1_astra import load_core
    view=Path(job)/'mechanics507'
    for name in ('components_remaining','b01_tap','b01_particles','b01_physics','b01_task_catalog'):
        module=sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve().parent!=view/'scripts':
            raise ValueError('Native mechanics module was imported from the authoritative source view: '+name)
    return load_core(view)


def validate_proof(proof,source,job,value):
    if (proof.get('schema')!=SCHEMA or proof.get('status')!='CPU_EXPLICIT_TAP_TEMPLATE_EQUAL_NOT_TARGET_SUCCESS'
            or proof.get('source')!=source or proof.get('mechanics_template_clip_id')!=507
            or proof.get('model_calls')!=0 or proof.get('simulator_calls')!=0 or proof.get('sdk_builder_executed')is not False
            or any(proof.get(k)is not None for k in ('target_task_success','target_physical_quality','source_persona_success'))
            or proof.get('model_budget')!=anchor.BUDGET or proof.get('termination_contract')!=anchor.TERMINATION
            or proof.get('qualification_sha256')!=anchor.sha(job/'native_tap507_qualification.json')
            or proof.get('core_byte_sha256')!=value['producer']['worker_sha256']):raise ValueError('Tap source CPU proof differs')
    rows=proof['rows']
    if len(rows)!=2 or rows[0]['source']!=anchor.SOURCE or rows[1]['source']!=source:raise ValueError('Tap proof rows differ')
    for key in ('constructor_signature','composed_candidate_sha256','initial_native_joints_rad','response_schema'):
        if rows[0][key]!=rows[1][key]:raise ValueError('Tap physics/reset/schema differs: '+key)
    anchor.verify_files(job,proof['implementation_sha256'])
    public=proof['public_contract']
    for item in (public['task'],public['observation']):
        if item.get('clip_id')!=source['number']or item.get('source_clip_id')!=source['number']or item.get('source_sample')!=source or item.get('mechanics_template_clip_id')!=507 or item.get('native_family')!=FAMILY:raise ValueError('Tap public source proof differs')
    if public['checker_sample']!={k:source[k]for k in ('dataset','sample_id')}or public['task']['key']!=f"v2d_clip{source['number']}_contact_components":raise ValueError('Tap checker/task proof differs')


def verify_job(job,*,runtime=None,number=None):
    job=Path(job);prepared=anchor.read(job/'prepared.json');source=prepared['source_sample'];relative,config=validate_catalog(source,job)
    value=anchor.validate_manifest(job/'native_tap507_qualification.json',runtime=runtime)
    if number is not None and source['number']!=number:raise ValueError('Tap job belongs to another target')
    if (prepared.get('clip_id')!=source['number']or prepared.get('native_family')!=FAMILY
            or prepared.get('component_implementation')!='native_tap_explicit_template_v1'or prepared.get('mechanics_template_clip_id')!=507
            or prepared.get('simulation_command')!=simulation_command(source['number'])or prepared.get('model_admitted')is not True
            or prepared.get('model_budget')!=anchor.BUDGET or prepared.get('termination_contract')!=anchor.TERMINATION
            or prepared.get('physics_environment')!=value['physics_environment']or prepared.get('persona')is not None):raise ValueError('Tap target dispatch/contract differs')
    broker=prepared['broker_command']
    if broker[broker.index('--task-filter')+1]!=f"v2d_clip{source['number']}_contact_components"or broker[broker.index('--max-requests')+1]!='4':raise ValueError('Tap target broker differs')
    anchor.verify_mechanics(job,value,prepared)
    view=job/'mechanics507';anchor.verify_files(view,value['producer']['files'])
    if anchor.sha(view/'scripts/native_tap507_core.py')!=value['producer']['worker_sha256']:raise ValueError('Private mechanics core changed')
    for name in ('source_sample.json','source_user.json','task_config.json'):
        if anchor.sha(view/name)!=anchor.sha(job/'anchor_inputs'/name):raise ValueError('Private507 input identity changed')
    if anchor.read(job/'source_sample.json')!=source or anchor.read(job/'task_config.json')!=config:raise ValueError('Tap target source/checker differs')
    original=anchor.read(job/'anchor_inputs/prepared.json')
    if original['source_sample']!=anchor.SOURCE or original['clip_id']!=507:raise ValueError('Saved anchor identity differs')
    for name in ('source_sample.json','source_user.json','task_config.json'):
        if anchor.sha(job/'anchor_inputs'/name)!=original['source_files'][name]:raise ValueError('Saved anchor input changed')
    binding=prepared['native_tap507_qualification']
    if (binding.get('anchor_clip_id')!=507 or binding.get('target_clip_id')!=source['number']
            or binding.get('target_success_inherited')is not False or binding.get('source_persona_success_inherited')is not False
            or binding.get('manifest_sha256')!=anchor.sha(job/'native_tap507_qualification.json')
            or binding.get('source_equivalence_sha256')!=anchor.sha(job/'native_tap_source_equivalence.json')):raise ValueError('Tap target qualification binding differs')
    validate_proof(anchor.read(job/'native_tap_source_equivalence.json'),source,job,value)
    from component_source_context import load_context
    load_context(job,source['number'])
    return prepared,value


def prepare_qualified(path,destination,runtime,source):
    value=anchor.validate_manifest(path,runtime=runtime);producer=Path(value['producer']['root']);relative,config=validate_catalog(source,producer)
    prepared,value=anchor.prepare_qualified(path,destination,runtime);job=Path(destination);saved=job/'anchor_inputs';saved.mkdir()
    for name in ('prepared.json','source_sample.json','source_user.json','task_config.json'):
        shutil.copy2(job/name,saved/name);prepared['source_files']['anchor_inputs/'+name]=anchor.sha(saved/name)
    view=job/'mechanics507';view.mkdir()
    for name in (*value['producer']['files'],'scripts/native_tap507_core.py','source_sample.json','source_user.json','task_config.json'):
        path=view/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(job/name,path);prepared['source_files']['mechanics507/'+name]=anchor.sha(path)
    from component_source_context import prepare_context
    context=prepare_context(producer,source['number'])
    for name,data in [('source_sample.json',source),('source_user.json',context),('task_config.json',config)]:
        (job/name).write_text(json.dumps(data,indent=2)+'\n');prepared['source_files'][name]=anchor.sha(job/name)
    anchor.copy_file(producer/relative,job/relative,job);prepared['source_files'][relative]=anchor.sha(job/relative)
    prepared['source_files'].update(context['input_sha256'])
    for name in HELPERS:
        shutil.copy2(Path(__file__).with_name(name),job/'scripts'/name);prepared['source_files']['scripts/'+name]=anchor.sha(job/'scripts'/name)
    prepared.update(clip_id=source['number'],source_sample=source,native_family=FAMILY,mechanics_template_clip_id=507,
        scope='Own-source authored fixed-base43DOF G1 with explicit qualified507 mounted-gate mechanics; no target outcome or source-persona inheritance',
        task_key=f"v2d_clip{source['number']}_contact_components",component_implementation='native_tap_explicit_template_v1',
        simulation_command=simulation_command(source['number']),source_context=dict(version=context['schema_version'],sha256=anchor.sha(job/'source_user.json'),source_persona_evaluation='N/A'))
    prepared['broker_command'][prepared['broker_command'].index('--task-filter')+1]=prepared['task_key']
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n')
    with(job/'native_tap_source_probe.log').open('x')as log:
        subprocess.run([str(runtime.python),str(job/'scripts/native_tap_source_probe.py'),'--job',str(job),'--out',str(job/'native_tap_source_equivalence.json')],cwd=job,env=runtime.environment(job),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    prepared['source_files']['native_tap_source_equivalence.json']=anchor.sha(job/'native_tap_source_equivalence.json')
    prepared['native_tap507_qualification'].update(anchor_clip_id=507,target_clip_id=source['number'],target_success_inherited=False,source_persona_success_inherited=False,source_equivalence_sha256=anchor.sha(job/'native_tap_source_equivalence.json'))
    (job/'prepared.json').write_text(json.dumps(prepared,indent=2)+'\n');return verify_job(job,runtime=runtime)


def verify_before_app(job,number):
    checked=subprocess.run([sys.executable,str(Path(job)/'scripts/native_tap_source_equivalence.py'),'--verify-job',str(job),'--clip',str(number)],cwd=job,capture_output=True,text=True,check=True,timeout=180)
    value=json.loads(checked.stdout);return value['prepared'],value['qualification']


def audit_actual(job,output,runtime):
    prepared,_=verify_job(job,runtime=runtime)
    subprocess.run([str(runtime.python),str(Path(job)/'scripts/audit_native_tap507.py'),'--evidence',str(Path(job)/'evidence'),'--out',str(output),'--clip',str(prepared['clip_id'])],cwd=job,env=runtime.environment(job),capture_output=True,text=True,check=True,timeout=240)
    return anchor.read(output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify-job',type=Path,required=True);p.add_argument('--clip',type=int,choices=TARGETS,required=True);a=p.parse_args()
    prepared,value=verify_job(a.verify_job,number=a.clip);print(json.dumps(dict(prepared=prepared,qualification=value)))


if __name__=='__main__':main()
