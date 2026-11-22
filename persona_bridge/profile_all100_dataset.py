"""Freeze a full-cohort, shared-profile, 100-task batched mapping study.

Task1/2 labels are preserved. Other task-local synthetic behavior labels are
balanced and fixed before inference. HRI is native-description-derived synthetic
evidence, not recorded robot interactions or imported MatrAIx preferences.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re

from .global_profile_pool import load_global_pool
from .task_profile_dataset import load_native_catalog
from .task_profile_stress import history_layer

PROTOCOL = "shared-profile-all100-batch/1.0"
CONDITIONS = ("contextual_distractors", "ambiguous_hri")
FAMILIES = ("subject_scope", "cancelled_trial", "prior_stage", "guest_exception")
IMPLEMENTATIONS = ("profile_all100_dataset.py", "profile_all100_astra.py", "profile_all100_bulk.py",
                   "global_profile_pool.py", "task_profile_stress.py", "task_profile_dataset.py",
                   "memory_astra.py", "memory.py", "memory_pipeline.py", "task_profile_pilot.py")


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(",", ":"),ensure_ascii=False,allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path,value):
    with Path(path).open("xb") as stream:
        stream.write(json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False).encode()+b"\n")


def readable(value):
    if isinstance(value,dict):
        return "; ".join(k.replace("_"," ")+": "+readable(v) for k,v in value.items())
    if isinstance(value,list):
        return ", ".join(readable(v) for v in value)
    return str(value).replace("_"," ")


def describe_case(raw,preferences):
    text=raw.get("preference_text") or readable(preferences)
    # Native persona names are case metadata, not evidence about a user.
    return re.sub(r"\b(?:User|Persona|Case)\s+[A-D]\b", "the person", text, flags=re.I).strip()


def native_catalog(repo_root):
    root=Path(repo_root)
    native=load_native_catalog(root)
    if native["task_count"]!=100 or native["native_case_count"]!=217:
        raise ValueError("The study requires the frozen100-task/217-case suite")
    public=[]
    for task in native["tasks"]:
        raw=read(root/"tasks"/task["folder"]/"config/personas.json")
        descriptions={label:describe_case(raw[label],prefs) for label,prefs in task["case_options"].items()}
        if len(set(descriptions.values()))!=len(descriptions):
            raise ValueError("Native behavior descriptions are not distinct: "+str(task["task_id"]))
        public.append({"task_id":f"{task['task_id']:03d}","instruction":task["instruction"],
                       "case_options":{label:{"behavior":description} for label,description in descriptions.items()}})
        task["hri_description_source"]="native preference_text; structured-preference rendering fallback"
        task["behavior_descriptions"]=descriptions
    return native,public


def make_history(uid,tid,gold,task,condition,seed):
    descriptions={label:case["behavior"] for label,case in task["case_options"].items()}
    rank=int(sha([PROTOCOL,"hri-family",seed,uid,tid]),16)
    rng=random.Random(int(sha([PROTOCOL,"hri-order",seed,uid,tid,condition]),16))
    if condition=="ambiguous_hri":
        if rank%2:
            events=["For this task, one current support record contains the following behavior description: "+desc
                    for desc in descriptions.values()]
            events.append("These records refer to the same routine circumstances and have equal current status. Their list order is not chronology; no acceptance or withdrawal identifies one as the user's current choice.")
            family="unresolved_conflict"
        else:
            events=["The available log for this task records maintenance, an item count and an appointment, but contains no accepted personal behavior or completed user-specific configuration for the current request."]
            family="missing_evidence"
        rng.shuffle(events)
        return events,family,list(descriptions)
    family=FAMILIES[rank%4]
    foils=[label for label in descriptions if label!=gold]
    foil=foils[rank%len(foils)]
    target="The retained routine-use record for this user accepted this behavioral description: "+descriptions[gold]
    other=descriptions[foil]
    if family=="subject_scope":
        distractor="A separate demonstration for a visiting colleague, not this user's routine episode, described: "+other
    elif family=="cancelled_trial":
        distractor="An abandoned proposal described the following alternative. The proposal was cancelled before use: "+other
    elif family=="prior_stage":
        distractor="An earlier exploratory setup record, superseded before the accepted routine-use episode, described: "+other
    else:
        distractor="A visitor-service exception, explicitly limited to that special occasion, described: "+other
    events=["The present instruction refers to this user's ordinary routine use. No visitor-only exception, abandoned proposal or superseded setup is active.",
            target,distractor]
    rng.shuffle(events)
    return events,family,[gold]


def frozen_labels(user_ids,task1_rows,task2_pool,public,seed):
    first={row["contract"]["user_id"]:row["contract"]["frozen_label"] for row in task1_rows}
    second={row["user_id"]:row["expected_persona"] for row in task2_pool}
    if set(first)!=set(user_ids) or set(second)!=set(user_ids):
        raise ValueError("Task1/2 label pools must match all frozen users")
    labels={uid:{"001":first[uid],"002":second[uid]} for uid in user_ids}
    for task in public:
        tid=task["task_id"]
        if tid in ("001","002"):
            continue
        choices=sorted(task["case_options"])
        ranked=sorted(user_ids,key=lambda uid:sha([PROTOCOL,"new-task-label",seed,tid,uid]))
        for index,uid in enumerate(ranked):
            labels[uid][tid]=choices[index%len(choices)]
    for uid,items in labels.items():
        if len(items)!=100 or any(label not in public[int(tid)-1]["case_options"] for tid,label in items.items()):
            raise ValueError("Frozen label table contains a non-native option")
    return labels


def prepare(out,repo_root,global_pool,task2_parent,task2_pilot,*,seed=20261109):
    from .profile_all100_astra import validate_request
    out,root=Path(out).resolve(),Path(repo_root).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Bulk preparation needs a new empty directory")
    global_manifest,profiles=load_global_pool(global_pool)
    if len(profiles)!=1000:
        raise ValueError("Full cohort must contain exactly1000 users")
    users=[profile["user_id"] for profile in profiles]
    source=Path(global_manifest["source_rows_file"])
    task1_rows=[json.loads(line) for line in source.read_text().splitlines()]
    task2_parent=Path(task2_parent).resolve();task2_pilot=Path(task2_pilot).resolve()
    parent_manifest=read(task2_parent/"manifest.json")
    pool_path=task2_parent/"private/task2_label_pool.json"
    if file_sha(pool_path)!=parent_manifest["task2_label_pool_sha256"]:
        raise ValueError("Original Task2 label pool changed")
    native,public=native_catalog(root)
    labels=frozen_labels(users,task1_rows,read(pool_path),public,seed)
    old_manifest=read(task2_pilot/"manifest.json")
    if old_manifest["global_profile_manifest_sha256"]!=file_sha(Path(global_pool)/"manifest.json"):
        raise ValueError("The all-task study must reuse the exact Task2 shared pool")
    old_rows=[json.loads(line) for line in (task2_pilot/"private/rows.jsonl").read_text().splitlines()]
    if file_sha(task2_pilot/"private/rows.jsonl")!=old_manifest["rows_sha256"]:
        raise ValueError("Frozen Task2 pilot inputs changed")
    reused={}
    for row in old_rows:
        condition="contextual_distractors" if row["arm"]=="task2_contextual_distractors" else "ambiguous_hri"
        reused[(row["user_id"],condition)]=row
    out.mkdir(parents=True,mode=0o700,exist_ok=True)
    private=out/"private";private.mkdir(mode=0o700)
    requests=private/"requests";requests.mkdir(mode=0o700)
    write_new(out/"native_catalog.json",native)
    write_new(private/"public_task_catalog.json",public)
    write_new(private/"frozen_user_task_labels.json",labels)
    with (private/"original_task2_pool.json").open("xb") as stream:
        stream.write(pool_path.read_bytes())
    batch_path=private/"batches.jsonl"
    family_counts=Counter();max_bytes=0
    with batch_path.open("xb") as batches:
        for profile in profiles:
            uid=profile["user_id"]
            for condition in CONDITIONS:
                histories={};families={};support={}
                for task in public:
                    tid=task["task_id"];gold=labels[uid][tid]
                    if tid=="002":
                        old=reused.get((uid,condition))
                        if old:
                            if old["contract"]["expected_persona"]!=gold or old["request"]["background"]!=profile["background"]:
                                raise ValueError("An existing Task2 input/label would change")
                            hri=deepcopy(old["request"]["history"])
                            family=old["contract"]["evidence_family"]
                            possible=old["contract"]["supported_personas"]
                        else:
                            rank=int(sha([PROTOCOL,"task2-family",seed,uid,condition]),16)
                            names=("object_scope","cancelled_trial","storage_vs_staging","guest_exception")
                            family=names[rank%4] if condition==CONDITIONS[0] else ("missing_evidence" if rank%2 else "unresolved_conflict")
                            hri,audit=history_layer(gold,family,seed=seed,user_id=uid)
                            possible=audit["supported_personas"]
                    else:
                        hri,family,possible=make_history(uid,tid,gold,task,condition,seed)
                    histories[tid]=hri;families[tid]=family;support[tid]=possible
                    family_counts[(condition,family)]+=1
                request={"background":deepcopy(profile["background"]),"task_catalog":public,"histories":histories}
                checked=validate_request(request)
                if sha(checked["background"])!=profile["profile_sha256"] or uid in json.dumps(checked):
                    raise ValueError("A batch rewrote its shared profile or exposed a private user ID")
                batch_id="u-"+sha([uid])[:20]+"-"+condition
                path=requests/(batch_id+".json");write_new(path,checked)
                max_bytes=max(max_bytes,len(encoded(checked)))
                contract={"batch_id":batch_id,"user_id":uid,"condition":condition,
                          "profile_sha256":profile["profile_sha256"],"request_path":str(path.relative_to(out)),
                          "request_file_sha256":file_sha(path),"request_sha256":sha(checked),
                          "expected_personas":labels[uid],"evidence_families":families,
                          "authored_hri_supported_personas":support}
                batches.write(encoded(contract)+b"\n")
    manifest={"protocol":PROTOCOL,"prepared_at_utc":datetime.now(timezone.utc).isoformat(),
              "users":1000,"tasks":100,"native_personas":217,"conditions":list(CONDITIONS),
              "planned_batches":2000,"planned_decisions":200000,"tasks_per_batch":100,
              "model":"gpt-6-astra","reasoning_effort":"low","seed":seed,
              "inference_contract":"One user/one condition per100-task batch; fixed profile and per-task HRI; forced native labels; no clarification or additional input.",
              "cross_task_hri_scope":"Model instructed to use only the HRI for each task; grounded and ambiguous conditions never share a request.",
              "hri_provenance":"Synthetic native-behavior-description-derived events; Task2 uses its previously frozen indirect-event protocol.",
              "new_labels":"Task3–100 balanced synthetic task-local target behaviors; authored before calls, not imported MatrAIx preferences.",
              "task1_task2_gold_preserved":True,"task2_existing_hri_reused":len(reused),
              "source_rows_file":str(source),"source_rows_sha256":file_sha(source),
              "global_profile_pool_dir":str(Path(global_pool).resolve()),
              "global_profile_manifest_sha256":file_sha(Path(global_pool)/"manifest.json"),
              "global_profiles_file_sha256":global_manifest["profiles_file_sha256"],
              "original_task2_pool_sha256":file_sha(pool_path),"task2_parent":str(task2_parent),
              "labels_sha256":file_sha(private/"frozen_user_task_labels.json"),
              "batches_sha256":file_sha(batch_path),"native_catalog_sha256":file_sha(out/"native_catalog.json"),
              "largest_request_bytes":max_bytes,
              "evidence_family_counts":{condition:{family:n for (c,family),n in family_counts.items() if c==condition} for condition in CONDITIONS},
              "implementation_sha256":{name:file_sha(Path(__file__).with_name(name)) for name in IMPLEMENTATIONS},
              "profile_rewrites_during_inference":0,"clarification_allowed":False,"additional_input_allowed":False,
              "model_calls_during_preparation":0,"simulator_runs":0}
    write_new(out/"manifest.json",manifest)
    return manifest
