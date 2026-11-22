"""Re-score packaged physical traces and verify the current source/artifact hashes."""
from pathlib import Path
import gzip
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from painter_speaker_volume.task_logic import evaluate
from painter_speaker_volume.runtime import source_manifest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest=json.loads((ROOT/"runtime_report.json").read_text())
    criteria=json.loads((ROOT/"config/success_criteria.json").read_text())
    checks={"current_task_id": manifest["task_id"] == 87};reports={};opposite_results={}
    expected={"A":("A","baseline",True),"B":("B","baseline",True),
              "no_action":("A","none",False),"wrong_button":("A","wrong_button",False)}
    paths={f["body_path"]:f["name"] for f in json.loads((ROOT/"config/fixture_metadata.json").read_text())}
    current_sources=source_manifest()
    for name,(persona,policy,expected_success) in expected.items():
        directory=ROOT/manifest["runs"][name]
        report=json.loads((directory/"report.json").read_text());reports[name]=report
        with gzip.open(directory/"trace.json.gz","rt") as stream:trace=json.load(stream)
        with gzip.open(directory/"contact_events.json.gz","rt") as stream:contacts=json.load(stream)
        result=evaluate(trace,report["persona"],criteria)
        opposite=evaluate(trace,"B" if report["persona"]=="A" else "A",criteria)
        opposite_results[name]=opposite
        checks[name+":declared_case"]=report["task_id"]==87 and report["persona"]==persona and report["policy"]==policy
        checks[name+":expected_result"]=result["success"] is expected_success and report["success"] is expected_success
        checks[name+":recorded_score_reproduces"]=result==report["evaluation"]
        checks[name+":opposite_score_reproduces"]=opposite==report["wrong_persona_evaluation"]
        checks[name+":runtime_integrity"]=bool(report["runtime_checks"]) and all(report["runtime_checks"].values())
        checks[name+":source_hashes"]=report["source_sha256"]==current_sources
        checks[name+":trace_hash"]=digest(directory/"trace.json.gz")==report["trace_sha256"]
        checks[name+":native_contact_hash"]=digest(directory/"contact_events.json.gz")==report["contact_events_sha256"]
        checks[name+":media_hashes"]=all((directory/p).is_file() and digest(directory/p)==h for p,h in report["artifacts"].items())
        checks[name+":volume_display_matches"]=report["final_volume_display_percent"]==result["metrics"]["final_volume_percent"]
        # Independently recover the evaluator's contact booleans from the raw
        # global native PhysX events, including sub-micro-Newton-second impulses.
        measured={}
        for event in contacts:
            if event["step"]<0 or event["impulse_Ns"]<=1e-9:
                continue
            if any(actor.startswith("/World/Robot/") for actor in event["actors"]):
                for actor in event["actors"]:
                    if actor in paths:measured.setdefault(event["step"],set()).add(paths[actor])
        checks[name+":native_contacts_reconstruct_trace"]=all(
            row["robot_contacts"]=={button:button in measured.get(index-1,set()) for button in paths.values()}
            for index,row in enumerate(trace))
        checks[name+":complete_physics_history"]=len(trace)==report["physics_steps"]+1
        checks[name+":reported_initial_is_first_sample"]=report["initial_state"]==trace[0]
        if name in ("A","B"):
            checks[name+":opposite_persona_fails"]=not evaluate(trace,"B" if name=="A" else "A",criteria)["success"]
            checks[name+":video_recorded"]=report["video_frames"]>0 and (directory/"episode.mp4").is_file()
    checks["A_B_identical_initial_physical_state"]=reports["A"]["initial_state"]==reports["B"]["initial_state"]
    checks["no_action_stays_at_50"]=reports["no_action"]["evaluation"]["metrics"]["final_volume_percent"]==50
    checks["wrong_button_is_other_personas_valid_action"]=opposite_results["wrong_button"]["success"] is True
    return {"passed":sum(checks.values()),"failed":sum(not x for x in checks.values()),"checks":checks}


if __name__=="__main__":
    result=verify()
    print(json.dumps(result,indent=2))
    sys.exit(bool(result["failed"]))
