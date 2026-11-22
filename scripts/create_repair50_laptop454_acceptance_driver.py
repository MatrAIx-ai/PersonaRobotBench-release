"""Build a 454-only object mechanics and causal negative-control experiment."""
from pathlib import Path
import argparse,ast,json,hashlib,difflib
p=argparse.ArgumentParser();p.add_argument('--scripts',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
base=a.scripts/'measure_repair50_arctic_solver_probe_isaac.py';out=a.scripts/'measure_repair50_laptop454_acceptance_isaac.py';assert not out.exists() and not a.receipt.exists()
original=base.read_text();text=original
needle='a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)';assert text.count(needle)==1
text=text.replace(needle,"p.add_argument('--passive-return-hinge',action='store_true')\np.add_argument('--counterfactual-no-hand-object-contact',action='store_true')\n"+needle)
needle="    object_class=metadata['sample_id'].split('/')[1].split('_')[0]";assert text.count(needle)==1
text=text.replace(needle,needle+"\n    assert package['id']==454 and object_class=='laptop'\n    assert a.author_object_dynamics and a.source_hand_collider_filters\n    assert a.passive_hinge_friction is None and not a.laptop_grip_rail_mm\n    assert not (a.counterfactual_no_hand_object_contact and a.held_negative)")
needle='        if a.passive_hinge_friction is not None:';assert text.count(needle)==1
block="""        if a.passive_return_hinge:
            from arctic_passive_return_hinge import configure as configure_return_hinge
            report['authored_passive_return_hinge']=configure_return_hinge(joint,author_links['top'],float(author_joint.find('limit').get('effort')))
            helper=Path(__file__).with_name('arctic_passive_return_hinge.py')
            (a.output/'passive_return_hinge_helper_snapshot.py').write_bytes(helper.read_bytes())
            report['author_object_dynamics'].update(passive_damping_only=False,passive_spring_and_damping=True)
"""
text=text.replace(needle,block+needle)
needle="    stage.Flatten().Export(str(a.output/'private_physical_initial.usdc'))";assert text.count(needle)==1
block="""    report['single_task_acceptance_candidate']={'id':454,'source_arrays_or_timestamps_modified':False,
        'task_success':'NOT_INFERRED_FROM_RUNNING_THIS_DRIVER','counterfactual':a.counterfactual_no_hand_object_contact}
    if a.counterfactual_no_hand_object_contact:
        hand_colliders=[];object_colliders=[]
        flags={str(prim.GetPath()):UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)}
        for path in flags:
            if path.startswith('/World/left/') or path.startswith('/World/right/'):hand_colliders.append(path)
            elif path.startswith('/World/object/'):object_colliders.append(path)
        assert hand_colliders and object_colliders
        pairs=[]
        for first in hand_colliders:
            for second in object_colliders:
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(first)).CreateFilteredPairsRel().AddTarget(second)
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(second)).CreateFilteredPairsRel().AddTarget(first)
                pairs.append([first,second])
        for path,flag in flags.items():assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get()==flag
        report['control']='SOURCE_MOTION_HAND_OBJECT_CONTACT_ABLATION_NEGATIVE_ONLY'
        report['contact_ablation_negative_only']={'hand_object_filter_pairs':pairs,'collision_enable_flags_unchanged':True,
            'not_a_deliverable_positive_scene':True,'purpose':'Causal diagnostic: same source and object mechanics without hand-object collision response'}
"""
text=text.replace(needle,block+needle);ast.parse(text);out.write_text(text)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a.receipt.write_text(json.dumps(dict(status='DERIVED_454_ONLY_SCENE_EXPERIMENT',base_sha256=sha(base),driver_sha256=sha(out),source_arrays_or_timestamps_modified=False,changes='Optional explicit passive object spring; separate contact-ablation negative only; inherited frozen source, torque caps, observations and numerical probes',diff=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True)))),indent=2));print(sha(out))
