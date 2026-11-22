"""Narrow collider-level translation of fixed source intra-hand exclusions.

Avoid filtering an articulation-root rigid body, whose backend scope may cover
the entire articulation. Existing direct-joint exclusions remain untouched.
"""
from pathlib import Path
import hashlib
from arctic_source_hand_pair_filters import configure as audit_source_body_pairs

def configure(stage,metadata,root):
    from pxr import UsdPhysics
    assert not any(UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets() for p in stage.Traverse()),'Use a clean baseline, not another filter experiment'
    source=audit_source_body_pairs(stage,metadata,root,apply=False)
    flags={str(p.GetPath()):UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    def owned(body):
        result=[]
        from pxr import Usd
        for prim in Usd.PrimRange(stage.GetPrimAtPath(body)):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
            ancestor=prim
            while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):ancestor=ancestor.GetParent()
            if str(ancestor.GetPath())!=body:continue
            assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.ArticulationRootAPI)
            result.append(str(prim.GetPath()))
        assert result,'Source body has no independently owned collider'
        return result
    expected=set();records=[]
    for pair in source['pairs']:
        if pair['same_body'] or pair['already_connected_joint_filtered']:continue
        one,two=pair['body_paths'];collider_pairs=[]
        for first in owned(one):
            for second in owned(two):
                assert first!=second
                expected.add(tuple(sorted([first,second])));collider_pairs.append([first,second])
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(first)).CreateFilteredPairsRel().AddTarget(second)
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(second)).CreateFilteredPairsRel().AddTarget(first)
        records.append(dict(source_body_pair=pair['source_body_pair'],collider_pairs=collider_pairs))
    actual=set()
    for prim in stage.Traverse():
        targets=UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
        if not targets:continue
        assert prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.HasAPI(UsdPhysics.ArticulationRootAPI) and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        for target in targets:
            other=stage.GetPrimAtPath(target)
            assert other.HasAPI(UsdPhysics.CollisionAPI) and not other.HasAPI(UsdPhysics.ArticulationRootAPI) and not other.HasAPI(UsdPhysics.RigidBodyAPI)
            actual.add(tuple(sorted([str(prim.GetPath()),str(target)])))
    assert actual==expected
    for path,enabled in flags.items():assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get()==enabled
    return dict(schema='source_sharpa_collider_filter_adapter_v1',source_revision=source['source_revision'],
        source_nonadjacent_body_pairs=len(records),authored_collider_pairs=len(expected),pairs=records,
        added_relation_set_exactly_matches_expected=True,articulation_root_filter_relations_added=0,
        collider_enable_flags_unchanged=True,cross_hand_filters_added=0,hand_object_filters_added=0,
        source_motion_or_timestamps_modified=False,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_body_auditor_sha256=source['helper_sha256'],
        scope='Authored exact collider-pair relation set; runtime backend filtering/contact response still requires verification')
