"""Run a frozen serial Medium queue only with explicit --execute.

Root-owned external work is observed, never restarted or killed. Owned cases
wait for RAM/shared-GPU admission, use a fresh resource guard, drain their own
broker and independently audit/score every completed physical model episode.
Valid policy failures complete a trial; infrastructure/provenance failures halt.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import resource
import subprocess
import time

from run_v2d_guarded import OwnedProcesses, atomic_report, available, process_snapshot

VERSION = "b06.qualified_astra_serial_manifest/1"
INTERVAL = 300.


def read(path): return json.loads(Path(path).read_text())


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value: raise ValueError(message)


def option(command, name):
    require(name in command and command.index(name) + 1 < len(command), "Missing frozen argv option " + name)
    return command[command.index(name)+1]


def model_activity(job):
    job=Path(job)
    return (len(list((job/"spool").glob("*/requests/*.json"))),
            len(list((job/"spool").glob("*/responses/*.receipt.json"))),
            len(list((job/"inference").glob("*/invocation.json"))))


def progress(job, episode):
    trace=Path(episode)/"trace.jsonl.gz"
    measured=[Path(episode)/name for name in("autonomous_events.json","telemetry.json")]
    return (*model_activity(job), trace.stat().st_size if trace.exists() else 0,
            *[path.stat().st_size if path.exists()else 0 for path in measured])


def lock_available(path):
    with Path(path).open("a") as stream:
        try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        fcntl.flock(stream,fcntl.LOCK_UN)
    return True


def notify(title, body):
    try:return subprocess.run(["notify-send",title,body],capture_output=True,timeout=5).returncode
    except (OSError,subprocess.TimeoutExpired):return None


def alive(identity):
    row=process_snapshot().get(identity.get("pid"))
    return bool(row and row["start"]==identity.get("start") and row["state"]!="Z")


def pristine(entry):
    return not Path(entry["episode"]).exists() and model_activity(entry["job"])==(0,0,0)


def foreign_brokers(job,*,proc_root=Path("/proc"),pids=None):
    result=[]
    for pid in process_snapshot()if pids is None else pids:
        try:
            process=Path(proc_root)/str(pid)
            args=[s.decode()for s in(process/"cmdline").read_bytes().split(b"\0")if s]
        except (OSError,UnicodeDecodeError):continue
        if any(Path(token).name=="astra_broker.py"for token in args)and"--remote-spool"in args:
            spool=Path(option(args,"--remote-spool")).expanduser()
            if not spool.is_absolute():
                try:spool=(process/"cwd").resolve(strict=True)/spool
                except OSError:continue
            if spool.resolve()==(Path(job)/"spool").resolve():result.append(pid)
    return result


def validate(path):
    manifest=read(path)
    require(manifest.get("schema_version")==VERSION,"Unknown serial model manifest")
    require(manifest.get("runner_sha256")==digest(__file__),"Runner differs from frozen manifest")
    require(manifest.get("interval_s")==INTERVAL,"The monitoring interval must remain five minutes")
    require(len(manifest.get("jobs",[]))==4 and {r["number"]for r in manifest["jobs"]}=={425,411,414,439},"Expected four independently qualified capsule cases")
    for record in manifest["input_files"]:
        require(digest(record["path"])==record["sha256"],"Frozen queue input changed: "+record["path"])
    for entry in manifest["jobs"]:
        contract=read(Path(entry["job"])/"contract.json")
        require(contract["model"]=="gpt-6-astra"and contract["reasoning_effort"]=="medium","Frozen model route differs")
        require(contract["number"]==entry["number"]and contract["budget"]["max_decisions"]==20,"Frozen task identity/budget differs")
        require(entry["ownership"]in("runner","root_external"),"Unknown process ownership")
        if entry["ownership"]=="runner":
            command=entry["broker_argv"]
            expected={"--host":"local","--remote-spool":str(Path(entry["job"])/"spool"),"--work":str(Path(entry["job"])/"inference"),
                "--reasoning-effort":"medium","--workers":"1","--prompt-policy":"v1","--max-requests":"20","--task-filter":entry["task_key"]}
            require(all(option(command,key)==value for key,value in expected.items()),"Broker route differs from frozen Medium protocol")
            require(not any(flag in command for flag in("--hint-runs","--hint-commits","--attempt-policy-map")),"Unexpected hint/prompt-policy inputs")
    return manifest


def completed_guard(entry):
    base=Path(entry["guard_base"])
    paths=[base,*sorted(base.parent.glob(base.name+"_attempt*"))]
    complete=[]
    for folder in paths:
        path=folder/"guard.json"
        if not path.exists():continue
        guard=read(path)
        require(guard.get("command")==entry["worker_argv"],"Guard belongs to a different frozen worker/job/output")
        if guard.get("status")in("blocked_shared_gpu_lock","blocked_host_memory"):
            require(guard.get("child_pid")is None and guard.get("child_exit_code")is None,"Blocked guard launched a child")
            continue
        status=guard.get("status")
        if status in("exited","guard_stopped","cleanup_failed","error","interrupted"):
            complete.append((path,guard))
        elif status in("not_started","running"):
            require(not guard.get("finished_at_utc")and guard.get("launcher_exit")is None,"Active guard status has a terminal receipt")
        else:raise ValueError("Unsupported resource-guard status; review required: "+str(status))
    require(len(complete)<=1,"Multiple executed guards exist for one frozen episode")
    return complete[0]if complete else None


def healthy_guard(guard):
    return (guard.get("status")=="exited"and guard.get("child_exit_code")==0 and guard.get("stop_reason")is None
            and not guard.get("cleanup_errors")and not(guard.get("cleanup")or{}).get("remaining"))


def external_blocked(entry):
    status_file=entry.get("external_status_file")
    state=read(status_file)if status_file and Path(status_file).exists()else{}
    if state.get("job")not in(None,entry["job"]):raise ValueError("External watcher monitors another job")
    exited=state.get("phase")=="BLOCKED_BROKER_EXITED"or not alive(entry["external_broker"])
    return exited and pristine(entry)


def completion_result(verification, audit, score):
    require(verification.get("status")=="MODEL_EPISODE_COMPLETED"and verification.get("physical_execution_completed")is True,
            "Physical model episode did not complete")
    require(audit.get("status")=="PASS_FULL_G1_INFERENCE_ACTION_PROVENANCE","Independent inference/action audit failed")
    require(audit.get("model_calls")==verification.get("model_calls"),"Independent model-call count differs")
    require(score.get("status")=="CPU_SCORING_COMPLETED","Independent CPU scoring did not complete")
    require(score.get("original_task_outcome")==verification.get("strict_task_outcome"),"Independent task score differs")
    require(score.get("physical_quality")==verification.get("physical_quality"),"Independent physical-quality score differs")
    accepted=score["original_task_outcome"]=="PASS"and score["physical_quality"].get("status")=="PASS"
    return {"status":"COMPLETED_POLICY_PASS"if accepted else"COMPLETED_FAILED_POLICY",
            "task_outcome":score["original_task_outcome"],"physical_quality":score["physical_quality"],
            "model_calls":verification["model_calls"],"valid_completed_trial":True}


def no_core_dumps():resource.setrlimit(resource.RLIMIT_CORE,(0,0))


class SerialRunner:
    def __init__(self,manifest,output,*,memory=available,lock_probe=lock_available,notifier=notify,
                 clock=time.monotonic,sleep=time.sleep,popen=subprocess.Popen,tracker=None):
        self.manifest,self.output=manifest,Path(output)
        self.memory,self.lock_probe,self.notifier=memory,lock_probe,notifier
        self.clock,self.sleep,self.popen=clock,sleep,popen
        self.tracker=tracker or OwnedProcesses();self.stop=False;self.owned_broker=None;self.drain_file=None
        self.state={"schema_version":"b06.qualified_astra_serial_status/1","phase":"PREPARED","completed":[],"blocked":[],"notifications":[]}
        self.last_notice={};self.last_progress=None;self.progress_at=self.clock()

    def save(self):atomic_report(self.output/"status.json",self.state)

    def event(self,phase,number=None,**fields):
        self.state.update(phase=phase,updated_unix=time.time(),**fields)
        if number is not None:self.state["current_number"]=number
        self.save()

    def alert(self,key,number,text):
        now=self.clock()
        if now-self.last_notice.get((key,number),-INTERVAL)>=INTERVAL:
            result=self.notifier("PersonaRobotBench "+key,f"Clip {number}: {text}")
            self.state["notifications"].append({"kind":key,"number":number,"message":text,"delivery_returncode":result,"unix":time.time()})
            self.last_notice[(key,number)]=now;self.save()

    def tick(self,entry,phase):
        require(not self.stop,"Runner interrupted; owned children will be cleaned up")
        current=progress(entry["job"],entry["episode"])
        if current!=self.last_progress:self.last_progress=current;self.progress_at=self.clock()
        elapsed=self.clock()-self.progress_at;key="STALLED"if elapsed>=INTERVAL else"PROGRESS"
        self.event(phase,entry["number"],observed_progress=list(current),seconds_without_progress=elapsed,model_progress_state=key)
        self.alert(key,entry["number"],f"{phase}; {elapsed:.0f}s since request/receipt/measured-artifact progress; requests={current[0]}, receipts={current[1]}, trace_bytes={current[3]}")

    def wait_admission(self,entry):
        while not self.stop:
            free=self.memory();gpu=self.lock_probe(self.manifest["shared_lock"])
            if free>=self.manifest["minimum_available_ram_bytes"]and gpu:return
            reason="WAITING_SHARED_GPU_LOCK"if not gpu else"WAITING_RAM"
            self.event(reason,entry["number"],available_host_ram_bytes=free)
            self.alert(reason,entry["number"],"Resource wait; no SDK or model request has been launched")
            self.sleep(5.)
        raise RuntimeError("Runner interrupted during resource wait")

    def child_environment(self,*,sdk=False):
        env=dict(os.environ);env.pop("PRB_ISAAC_LOCK_HELD",None)
        env.update(self.manifest["sdk_environment"]if sdk else self.manifest["broker_environment"])
        if not sdk:env.pop("PYTHONPATH",None);env.pop("PYTHONHOME",None)
        return env

    def drain_owned_broker(self,entry):
        if self.owned_broker is None:return
        self.drain_file.touch(exist_ok=False)
        start=self.clock()
        while self.owned_broker.poll()is None and self.clock()-start<270.:
            self.tick(entry,"DRAINING_OWNED_BROKER");self.sleep(2.)
        require(self.owned_broker.poll()is not None,"Owned broker exceeded its drain deadline")
        require(self.owned_broker.returncode==0,"Owned broker exited with an error")
        self.owned_broker=None

    def audit_and_score(self,entry,guard):
        require(healthy_guard(guard),"SDK guard or owned cleanup failed")
        require(guard.get("command")==entry["worker_argv"],"Completed guard binds another SDK job/output")
        destination=self.output/f"clip_{entry['number']}_independent"
        destination.mkdir()
        audit_file=destination/"inference_action_audit.json";score_dir=destination/"cpu_score"
        commands=[[*self.manifest["cpu_prefix"],str(Path(self.manifest["root"])/"scripts/audit_arctic_g1_astra.py"),"--job",entry["job"],"--episode",entry["episode"],"--out",str(audit_file)],
                  [*self.manifest["cpu_prefix"],str(Path(self.manifest["root"])/"scripts/score_arctic_g1_episode.py"),"--job",entry["job"],"--episode",entry["episode"],"--out",str(score_dir)]]
        for index,command in enumerate(commands):
            with(destination/f"command_{index}.log").open("x")as log:
                child=self.popen(command,cwd=self.manifest["root"],env=self.child_environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=no_core_dumps)
                self.tracker.register(child)
                while child.poll()is None:self.tick(entry,"CPU_INDEPENDENT_VERIFICATION");self.sleep(2.)
                require(child.returncode==0,"Independent audit/scoring command failed")
        audited=read(audit_file)
        require(audited.get("frozen_contract_sha256")==digest(Path(entry["job"])/"contract.json"),"Independent audit belongs to another frozen contract")
        result=completion_result(read(Path(entry["episode"])/"verification.json"),audited,read(score_dir/"score.json"))
        result.update(number=entry["number"],episode=entry["episode"],audit=str(audit_file),score=str(score_dir/"score.json"))
        atomic_report(destination/"result.json",result);self.state["completed"].append(result);self.save()

    def external(self,entry):
        while not self.stop:
            finished=completed_guard(entry)
            if finished:
                self.audit_and_score(entry,finished[1]);return
            if external_blocked(entry):
                value={"number":entry["number"],"status":"BLOCKED_BROKER_EXITED","restarted":False,"model_activity":list(model_activity(entry["job"]))}
                self.state["blocked"].append(value);self.event("BLOCKED_BROKER_EXITED",entry["number"])
                self.alert("BLOCKED_BROKER_EXITED",entry["number"],"Root-owned broker exited before SDK/model launch; other qualified cases may proceed")
                return
            path=entry.get("external_status_file")
            if pristine(entry)and path and Path(path).exists()and read(path).get("phase")=="WAITING_RESOURCE":
                self.progress_at=self.clock()
                self.event("OBSERVING_ROOT_EXTERNAL_RESOURCE_WAIT",entry["number"])
                self.alert("EXTERNAL_RESOURCE_WAIT",entry["number"],"Root watcher is waiting for RAM/GPU; no model or SDK launch")
                self.sleep(5.);continue
            self.tick(entry,"OBSERVING_ROOT_OWNED_EXTERNAL_CASE");self.sleep(5.)
        raise RuntimeError("Runner interrupted while observing external work")

    def owned(self,entry):
        require(pristine(entry),"This frozen model job already has episode or inference activity; preserve it for review")
        require(completed_guard(entry)is None,"A prior executed/error guard needs review; no automatic model retry")
        for attempt in range(1,1001):
            guard_dir=Path(str(entry["guard_base"])+f"_attempt{attempt:02d}")
            if guard_dir.exists():continue
            self.wait_admission(entry)
            require(pristine(entry),"Model activity appeared during resource waiting")
            require(not foreign_brokers(entry["job"]),"An unowned broker already serves this spool; coordinate with its owner")
            folder=self.output/f"clip_{entry['number']}_attempt{attempt:02d}";folder.mkdir()
            self.drain_file=folder/"broker.drain"
            command=[str(self.drain_file)if token=="{DRAIN_FILE}"else token for token in entry["broker_argv"]]
            broker_log=(folder/"broker.log").open("x")
            self.owned_broker=self.popen(command,cwd=self.manifest["root"],env=self.child_environment(),stdout=broker_log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=no_core_dumps)
            self.tracker.register(self.owned_broker);broker_log.close()
            command=[str(guard_dir)if token=="{GUARD_DIR}"else token for token in entry["guard_argv"]]
            with(folder/"guard_launcher.log").open("x")as log:
                guard=self.popen(command,cwd=self.manifest["root"],env=self.child_environment(sdk=True),stdout=log,stderr=subprocess.STDOUT,start_new_session=True,preexec_fn=no_core_dumps)
                self.tracker.register(guard)
                while guard.poll()is None:
                    if self.owned_broker.poll()is not None:
                        requests,receipts,_=model_activity(entry["job"])
                        report=Path(entry["episode"])/"verification.json"
                        completed=report.exists()and read(report).get("status")=="MODEL_EPISODE_COMPLETED"
                        require(self.owned_broker.returncode==0 and(requests==receipts==20 or completed),"Owned broker exited before completing the frozen model budget/episode")
                    self.tick(entry,"RUNNING_GUARDED_MODEL_EPISODE");self.sleep(2.)
            self.drain_owned_broker(entry)
            receipt=read(guard_dir/"guard.json")
            if receipt.get("status")in("blocked_shared_gpu_lock","blocked_host_memory"):
                require(receipt.get("child_pid")is None and pristine(entry),"Resource-blocked attempt actually launched work")
                self.alert(receipt["status"],entry["number"],"Guard launched no SDK child; waiting before a fresh resource-only attempt")
                continue
            require(guard.returncode==0,"SDK guard returned a failure")
            self.audit_and_score(entry,receipt);return
        raise RuntimeError("Too many resource-only attempts; review admission")

    def run(self):
        self.tracker.enable_subreaper()
        try:
            for entry in self.manifest["jobs"]:
                self.last_progress=None;self.progress_at=self.clock()
                self.external(entry)if entry["ownership"]=="root_external"else self.owned(entry)
            self.event("COMPLETED_WITH_EXTERNAL_CASE_BLOCKED"if self.state["blocked"]else"COMPLETED")
        except BaseException as exc:
            self.event("HALTED_INFRASTRUCTURE_OR_PROVENANCE",error=type(exc).__name__+": "+str(exc))
            self.alert("HALTED",self.state.get("current_number"),str(exc))
            if self.owned_broker is not None and not self.drain_file.exists():self.drain_file.touch()
            raise
        finally:
            try:
                cleanup=self.tracker.cleanup();self.state["owned_process_cleanup"]=cleanup
                if cleanup.get("remaining"):self.state["phase"]="HALTED_OWNED_PROCESS_CLEANUP"
                self.save()
            finally:self.tracker.restore_subreaper()
            require(not cleanup.get("remaining"),"Owned descendants remain after cleanup")
        return self.state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args();manifest=validate(args.manifest)
    if not args.execute:
        print(json.dumps({"status":"VALIDATED_NOT_EXECUTED","jobs":len(manifest["jobs"]),"new_model_calls":0,"new_simulations":0}));return
    args.out.mkdir(parents=True,exist_ok=False);runner=SerialRunner(manifest,args.out)
    for signum in(signal.SIGINT,signal.SIGTERM):signal.signal(signum,lambda *_:setattr(runner,"stop",True))
    runner.run()


if __name__=="__main__":main()
