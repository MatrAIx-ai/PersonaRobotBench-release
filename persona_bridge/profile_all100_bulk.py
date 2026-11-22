"""Durable resource-guarded execution of frozen100-task Astra batches."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import statistics
import time

from .profile_all100_dataset import read, file_sha, sha
from .task_profile_pilot import write_json, available_ram_gib


def now():
    return datetime.now(timezone.utc).isoformat()


def report(out,contracts,records,active,*,status,reason,workers,started,admissions):
    totals=Counter();usage=Counter();conditions={};tasks={};users={}
    native=read(out/"native_catalog.json")
    names={f"{t['task_id']:03d}":t["folder"] for t in native["tasks"]}
    for contract in contracts:
        record=records.get(contract["batch_id"])
        if not record:
            continue
        condition=contract["condition"]
        c=conditions.setdefault(condition,{"correct":0,"completed":0,"errors":0})
        user=users.setdefault(contract["user_id"],{})
        uc=user.setdefault(condition,{"correct":0,"completed":0})
        completed=record["status"]=="completed"
        for tid,gold in contract["expected_personas"].items():
            t=tasks.setdefault(tid,{"folder":names[tid],"conditions":{}})
            tc=t["conditions"].setdefault(condition,{"correct":0,"completed":0,"errors":0,"confusion_matrix":{}})
            if completed:
                pred=record["predictions"][tid];right=int(pred==gold)
                totals["completed"]+=1;totals["correct"]+=right
                c["completed"]+=1;c["correct"]+=right
                uc["completed"]+=1;uc["correct"]+=right
                tc["completed"]+=1;tc["correct"]+=right
                matrix=tc["confusion_matrix"].setdefault(gold,{})
                matrix[pred]=matrix.get(pred,0)+1
            else:
                totals["errors"]+=1;c["errors"]+=1;tc["errors"]+=1
    for c in conditions.values():
        c["accuracy"]=c["correct"]/c["completed"] if c["completed"] else None
    for t in tasks.values():
        for c in t["conditions"].values():
            c["accuracy"]=c["correct"]/c["completed"] if c["completed"] else None
            c["per_persona"]={gold:{"total":sum(preds.values()),"correct":preds.get(gold,0),
                "accuracy":preds.get(gold,0)/sum(preds.values())} for gold,preds in c["confusion_matrix"].items() if sum(preds.values())}
    # Unique receipts, including failed attempts, are accounted separately from
    # successful batch records and never counted again on a cached recovery.
    seen=set()
    for path in (out/"private/attempts").glob("*.json"):
        attempt=read(path);receipt=attempt.get("receipt") or {}
        key=receipt.get("attempt_id")
        if key and key not in seen and not receipt.get("cache_hit"):
            seen.add(key);usage.update(receipt.get("usage") or {})
    total=sum(len(c["expected_personas"]) for c in contracts)
    summary={"protocol":"shared-profile-all100-batch/1.0","model":"gpt-6-astra","reasoning_effort":"low",
             "status":status,"state":status,"paused_reason":reason,"runner_pid":os.getpid(),
             "heartbeat_at_utc":now(),"completed":totals["completed"],"correct":totals["correct"],
             "errors":totals["errors"],"total":total,"pending":total-totals["completed"]-totals["errors"],
             "overall_accuracy":totals["correct"]/totals["completed"] if totals["completed"] else None,
             "batches_completed":sum(r["status"]=="completed" for r in records.values()),
             "batches_failed":sum(r["status"]=="error" for r in records.values()),"batches_total":len(contracts),
             "cli_launches_observed":len(seen),"global_launch_reservations":len(admissions),
             "active_queries":[{"query_id":c["batch_id"],"worker":index,"started_at_utc":tick}
                               for c,index,tick in active.values()],
             "workers":workers,"elapsed_seconds":round(time.monotonic()-started,2),
             "conditions":conditions,"per_task":tasks,"token_usage":dict(usage),
             "users_with_any_result":len(users),"profile_pool_users":1000,
             "clarification_allowed":False,"additional_input_allowed":False,"new_simulator_runs":0,
             "batch_isolation":"One user and one HRI condition per batch; task-scoped HRI is explicitly separated.",
             "internal_api_retries_verified":False}
    write_json(out/"progress.json",summary)
    write_json(out/"report.json",summary)
    return summary


def final_statistics(out,contracts,records,summary):
    if summary["completed"]!=summary["total"] or summary["errors"]:
        return
    private=out/"private";per_user={}
    with (private/"trial_results.jsonl").open("w") as stream:
        for c in contracts:
            predictions=records[c["batch_id"]]["predictions"]
            for tid,gold in c["expected_personas"].items():
                pred=predictions[tid]
                row={"user_id":c["user_id"],"task_id":int(tid),"condition":c["condition"],
                     "expected_persona":gold,"predicted_persona":pred,"correct":pred==gold,
                     "profile_sha256":c["profile_sha256"],"hri_family":c["evidence_families"][tid]}
                stream.write(json.dumps(row,separators=(",", ":"))+"\n")
                key=(c["user_id"],c["condition"])
                cell=per_user.setdefault(key,[0,0]);cell[0]+=int(pred==gold);cell[1]+=1
    users={}
    for condition in summary["conditions"]:
        rates=sorted(v[0]/v[1] for (uid,c),v in per_user.items() if c==condition)
        users[condition]={"users":len(rates),"mean":statistics.mean(rates),"min":min(rates),"max":max(rates),
                          "median":statistics.median(rates),"q10":rates[int(.1*(len(rates)-1))],"q90":rates[int(.9*(len(rates)-1))]}
    result={**summary,"per_user_accuracy_summary":users,"completed_all_200000":True,
            "inference_scope":"Persona classification only; no new robot-policy rollouts.",
            "hri_scope":"Native-description-derived synthetic HRI; older Task2 indirect HRI preserved.",
            "interval_scope":"Paired users and multiple tasks; report task/user-stratified metrics rather than a pooled independent-trial confidence interval."}
    write_json(out/"statistics.json",result)
    lines=["# Astra Low: all100 tasks, shared1000-user profile pool","",
           f"Completed **{summary['completed']:,} / {summary['total']:,}** forced persona classifications; errors: **0**.","",
           "| HRI condition | Correct | Total | Accuracy |","|---|---:|---:|---:|"]
    for condition,c in summary["conditions"].items():
        lines.append(f"|{condition}|{c['correct']:,}|{c['completed']:,}|{100*c['accuracy']:.2f}%|")
    lines.extend(["",f"Overall: **{100*summary['overall_accuracy']:.2f}%**.","",
                  "One frozen global profile per user is reused across all100 tasks. All HRI and task-local labels were frozen before inference. Each batch contains one user and one condition, with100 task outputs. No clarification or additional input was allowed.","",
                  "The contextual condition contains native-goal-derived synthetic accepted episodes and scoped distractors. The ambiguous condition contains missing HRI or equally current alternatives. Their mixture is reported with separate condition results.","",
                  "Task1/2 labels retain their previous frozen values; Task3–100 labels are a newly authored, balanced synthetic task-local extension. Classification is evaluated against those latent behavior labels; this is not a survey of real users or an estimate of population preference frequencies.","",
                  "## Per-task results","","| Task | Contextual | Ambiguous |","|---|---:|---:|"])
    for tid,task in sorted(summary["per_task"].items()):
        c=task["conditions"]
        lines.append(f"|{int(tid)} {task['folder']}|{100*c['contextual_distractors']['accuracy']:.2f}%|{100*c['ambiguous_hri']['accuracy']:.2f}%|")
    (out/"statistics.md").write_text("\n".join(lines)+"\n")


def run(args):
    from .profile_all100_astra import AstraTaskBatchResolver,verify_saved_attempt
    from .global_profile_pool import load_global_pool
    out=args.out.resolve();m=read(out/"manifest.json")
    if file_sha(out/"private/batches.jsonl")!=m["batches_sha256"]:
        raise ValueError("Frozen batch contracts changed")
    if file_sha(out/"private/frozen_user_task_labels.json")!=m["labels_sha256"]:
        raise ValueError("Frozen behavior labels changed")
    if file_sha(m["source_rows_file"])!=m["source_rows_sha256"]:
        raise ValueError("Original profiles/Task1 labels changed")
    for name,expected in m["implementation_sha256"].items():
        if file_sha(Path(__file__).with_name(name))!=expected:
            raise ValueError("Pinned implementation changed: "+name)
    _,profiles=load_global_pool(m["global_profile_pool_dir"])
    by_user={p["user_id"]:p for p in profiles}
    if file_sha(Path(m["global_profile_pool_dir"])/"manifest.json")!=m["global_profile_manifest_sha256"]:
        raise ValueError("The shared profile pool manifest changed")
    contracts=[json.loads(line) for line in (out/"private/batches.jsonl").read_text().splitlines()]
    runtime=out/"runtime";runtime.mkdir(exist_ok=True)
    for folder in ["batch_records","attempts","cache"]:
        (out/"private"/folder).mkdir(exist_ok=True,mode=0o700)
    import fcntl
    lock=(runtime/"runner.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger_path=runtime/"admissions.jsonl"
    admissions=[json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    counts=Counter(row["batch_id"] for row in admissions)
    records={};pending=[]
    for c in contracts:
        path=out/"private/batch_records"/(c["batch_id"]+".json")
        if path.exists():
            rec=read(path)
            if rec["request_sha256"]!=c["request_sha256"]:
                raise ValueError("Saved result is bound to another input")
            if rec["status"]=="completed":
                req=read(out/c["request_path"])
                verify_saved_attempt(req,rec["receipt"],out/"private/cache"/str(rec["worker"]))
                if rec["predictions"]!=read(out/"private/cache"/str(rec["worker"])/(rec["receipt"]["cache_key"]+".response.json")):
                    raise ValueError("Saved predictions differ from raw model response")
            elif args.retry_errors:
                archive=out/"private/failed_records_archive";archive.mkdir(exist_ok=True)
                path.rename(archive/(c["batch_id"]+"."+str(time.time_ns())+".json"))
                pending.append(c)
                continue
            records[c["batch_id"]]=rec
        else:
            pending.append(c)
    stop=False;reason=None;started=time.monotonic();active={}
    def on_signal(signum,frame):
        nonlocal stop,reason
        stop=True;reason="signal_"+str(signum)
    signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal)
    resolvers=[AstraTaskBatchResolver(codex_binary=args.codex_binary,cache_dir=out/"private/cache"/str(i),
                 timeout_s=args.timeout,max_launches=args.admission_cap) for i in range(args.workers)]
    def one(c,index,attempt):
        tick=time.monotonic();rec={"batch_id":c["batch_id"],"attempt":attempt,"worker":index,
               "request_sha256":c["request_sha256"],"started_at_utc":now()}
        try:
            path=out/c["request_path"]
            if file_sha(path)!=c["request_file_sha256"]:
                raise ValueError("Frozen request file changed")
            req=read(path)
            if sha(req["background"])!=by_user[c["user_id"]]["profile_sha256"]:
                raise ValueError("Batch altered a user's shared profile")
            predictions=resolvers[index](req);receipt=resolvers[index].receipts[-1];rec["receipt"]=receipt
            proof=verify_saved_attempt(req,receipt,resolvers[index].cache_dir)
            rec.update(status="completed",predictions=predictions,verified_artifacts=proof)
        except Exception as error:
            rec.update(status="error",error_kind=getattr(error,"kind",type(error).__name__),error=str(error),
                       receipt=getattr(error,"receipt",None) or rec.get("receipt"))
        rec.update(finished_at_utc=now(),duration_s=round(time.monotonic()-tick,3))
        write_json(out/"private/attempts"/(c["batch_id"]+f".{attempt:03d}.json"),rec)
        return rec
    last_report=0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while pending or active:
            free=set(range(args.workers))-{i for _,i,_ in active.values()}
            ram=available_ram_gib()
            if not stop and ram>=args.min_ram_gib:
                for index in sorted(free):
                    if not pending:break
                    if len(admissions)>=args.admission_cap:
                        stop=True;reason="admission_cap";break
                    c=pending.pop(0);attempt=counts[c["batch_id"]]+1
                    if attempt>args.max_attempts:
                        raise ValueError("An interrupted batch needs receipt recovery before exceeding its attempt cap")
                    tick=now();admission={"batch_id":c["batch_id"],"attempt":attempt,"worker":index,
                                        "request_sha256":c["request_sha256"],"reserved_at_utc":tick}
                    with ledger_path.open("a") as stream:
                        stream.write(json.dumps(admission,separators=(",", ":"))+"\n");stream.flush();os.fsync(stream.fileno())
                    admissions.append(admission);counts[c["batch_id"]]=attempt
                    active[pool.submit(one,c,index,attempt)]=(c,index,tick)
            state="paused" if stop and not active else "stopping" if stop else "running" if active else "waiting_for_memory"
            if time.monotonic()-last_report>=5:
                report(out,contracts,records,active,status=state,reason=reason,workers=args.workers,started=started,admissions=admissions)
                last_report=time.monotonic()
            if not active:
                if stop:break
                time.sleep(2);continue
            done,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                c,index,tick=active.pop(future);rec=future.result()
                if rec.get("error_kind")=="quota_exhausted":
                    pending.insert(0,c);stop=True;reason="quota_exhausted"
                elif rec["status"]=="error" and counts[c["batch_id"]]<args.max_attempts:
                    pending.append(c)
                else:
                    write_json(out/"private/batch_records"/(c["batch_id"]+".json"),rec)
                    records[c["batch_id"]]=rec
                print(json.dumps({"batch_id":c["batch_id"],"condition":c["condition"],"status":rec["status"],
                     "duration_s":rec["duration_s"],"error_kind":rec.get("error_kind"),"saved_batches":len(records)}),flush=True)
    status="completed" if not pending and not active else "paused"
    summary=report(out,contracts,records,active,status=status,reason=reason,workers=args.workers,started=started,admissions=admissions)
    if summary["completed"]==summary["total"] and not summary["errors"]:
        load_global_pool(m["global_profile_pool_dir"])
        if (file_sha(out/"private/batches.jsonl")!=m["batches_sha256"]
                or file_sha(out/"private/frozen_user_task_labels.json")!=m["labels_sha256"]
                or file_sha(m["source_rows_file"])!=m["source_rows_sha256"]):
            raise ValueError("Post-run frozen source integrity check failed")
        observed=set()
        for c in contracts:
            rec=records[c["batch_id"]];req=read(out/c["request_path"])
            if file_sha(out/c["request_path"])!=c["request_file_sha256"]:
                raise ValueError("Post-run fixed request changed")
            proof=verify_saved_attempt(req,rec["receipt"],out/"private/cache"/str(rec["worker"]))
            observed.add(rec["receipt"]["attempt_id"])
        write_json(out/"audit.json",{"passed":True,"users":1000,"tasks":100,"decisions":200000,
                   "completed_batch_receipts":len(observed),"profile_rewrites":0,
                   "clarification_outputs":0,"additional_input_turns":0,"all_request_and_response_bindings_verified":True})
    final_statistics(out,contracts,records,summary)
    print(json.dumps({"status":status,"completed":summary["completed"],"total":summary["total"],"errors":summary["errors"],"reason":reason}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    prep.add_argument("--out",type=Path,required=True);prep.add_argument("--repo-root",type=Path,required=True)
    prep.add_argument("--global-pool",type=Path,required=True);prep.add_argument("--task2-parent",type=Path,required=True)
    prep.add_argument("--task2-pilot",type=Path,required=True)
    runner=sub.add_parser("run")
    runner.add_argument("--out",type=Path,required=True);runner.add_argument("--codex-binary",required=True)
    runner.add_argument("--workers",type=int,choices=(1,2,3,4),default=4)
    runner.add_argument("--min-ram-gib",type=float,default=2);runner.add_argument("--timeout",type=float,default=240)
    runner.add_argument("--admission-cap",type=int,default=4000);runner.add_argument("--max-attempts",type=int,default=2)
    runner.add_argument("--retry-errors",action="store_true")
    args=parser.parse_args()
    if args.command=="prepare":
        from .profile_all100_dataset import prepare
        manifest=prepare(args.out,args.repo_root,args.global_pool,args.task2_parent,args.task2_pilot)
        print(json.dumps({k:manifest[k] for k in ["planned_batches","planned_decisions","largest_request_bytes"]}))
    else:run(args)


if __name__=="__main__":main()
