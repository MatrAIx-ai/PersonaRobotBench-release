"""Translate pinned source Sharpa self-contact exclusions, never object pairs.

Every collider remains enabled. Only source-authored intra-hand body pairs are
filtered; cross-hand and hand-object collisions retain the baseline behavior.
"""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET

EXPECTED_XML={
 'left':'cc92ce4bf22bbe4a4f708297acbc3367721702fcd15e85cf99a152ed15354cc5',
 'right':'db65a8bf484d7ac2d153eeb76e458baac0bada27d7ff3d28a3e0873b0b62b107'}

def configure(stage,metadata,root,apply=True):
    from pxr import UsdPhysics
    assets=Path(root)/'work/v2d_runtime_8c778f9/robotic_grounding/source/robotic_grounding/robotic_grounding/assets'
    connected=set()
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint=UsdPhysics.Joint(prim);a=joint.GetBody0Rel().GetTargets();b=joint.GetBody1Rel().GetTargets()
            if a and b and joint.GetCollisionEnabledAttr().Get() is False:
                connected.add(frozenset([str(a[0]),str(b[0])]))
    records=[];colliders=[]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append((str(prim.GetPath()),UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()))
    for side in ('left','right'):
        xml=assets/f'xmls/sharpawave/{side}_sharpawave.xml'
        assert hashlib.sha256(xml.read_bytes()).hexdigest()==EXPECTED_XML[side]
        tree=ET.parse(xml).getroot();known=metadata['actor_prim_paths'][side]
        exclusions=tree.findall('contact/exclude');assert exclusions
        for item in exclusions:
            one,two=item.get('body1'),item.get('body2')
            assert one in known and two in known,'Review source body ownership before filtering'
            first,second=known[one],known[two]
            assert first.startswith('/World/'+side+'/') and second.startswith('/World/'+side+'/')
            assert stage.GetPrimAtPath(first).HasAPI(UsdPhysics.RigidBodyAPI)
            assert stage.GetPrimAtPath(second).HasAPI(UsdPhysics.RigidBodyAPI)
            same=first==second
            explicit_before=second in [str(v) for v in UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(first)).GetFilteredPairsRel().GetTargets()]
            adjacent=frozenset([first,second]) in connected
            if apply and not same:
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(first)).CreateFilteredPairsRel().AddTarget(second)
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(second)).CreateFilteredPairsRel().AddTarget(first)
            records.append(dict(side=side,source_body_pair=[one,two],body_paths=[first,second],
                source_xml_sha256=EXPECTED_XML[side],same_body=same,already_connected_joint_filtered=adjacent,
                already_explicit_pair_filtered=explicit_before,
                additional_nonadjacent_source_pair=not same and not adjacent and not explicit_before))
    for path,enabled in colliders:
        assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get()==enabled
    return dict(schema='source_sharpa_pair_filter_adapter_v1',source_revision='8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef',
        applied=apply,source_exclusions=len(records),additional_nonadjacent_source_pairs=sum(r['additional_nonadjacent_source_pair'] for r in records),
        pairs=records,collider_enable_flags_unchanged=True,cross_hand_filters_added=0,hand_object_filters_added=0,
        source_motion_or_timestamps_modified=False,source_authored_robot_self_collision_semantics=True,
        provenance='Pinned MJCF contact/exclude body pairs only; not a task-score-selected blacklist',
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
