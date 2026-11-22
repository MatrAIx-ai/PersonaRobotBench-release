"""Temporal scoring from measured trajectories and explicitly supplied evidence.

Neither reference poses nor policy action dictionaries establish a performance.
The event channel belongs to trusted instrumentation. Synthetic fixtures exercise
the evaluator only and are always labelled in the result.
"""
import copy
import math
from scripts.task_kit import TaskLogic, rotation, dot

EVENT_FIELDS = {
    "hit": {"position", "velocity", "force_n"}, "net_cross": {"position", "velocity"},
    "bounce": {"position", "velocity", "force_n"},
    "stroke": {"points", "force_n", "end_time"},
    "cleaning_sample": {"position", "suction_pa", "removed_mass_g"},
    "presentation": {"feature", "visible_fraction", "camera", "end_time"},
    "tool_contact": {"tool", "object", "force_n", "normal", "position"},
    "support_contact": {"body", "other", "force_n", "position"},
    "visibility": {"location", "visible_objects", "visible_fraction", "camera"},
    "measurement": {"feature", "tool", "contact_points", "reading_m", "force_n"},
    "temperature": {"object", "apparatus", "temperature_c"},
    "receiver_grasp": {"object", "force_n"}, "robot_release": {"object"},
    "deposit": {"object", "destination", "position"},
}
TASK_EVENTS = {
    "table_tennis": {"hit", "net_cross", "bounce"}, "walking_companion": set(),
    "tree_drawing": {"stroke"}, "vacuum_cleaning": {"cleaning_sample"},
    "object_inspection": {"presentation"}, "part_retrieval": {"tool_contact", "support_contact"},
    "modular_disassembly": set(), "object_search": {"visibility"}, "greeting": set(),
    "part_measurement": {"measurement"}, "vegetable_cooking": {"support_contact", "tool_contact", "temperature"},
    "door_assistance": {"support_contact"}, "tool_handover": {"receiver_grasp", "robot_release"},
    "workstation_cleanup": {"tool_contact", "deposit"},
}


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
        raise ValueError("Evidence numbers must be finite real values")
    return float(value)


def vec(values, count=3):
    if not isinstance(values,(list,tuple)) or len(values)!=count: raise ValueError("Wrong evidence vector length")
    return [finite(v) for v in values]


def validate_event(event, task_type):
    if not isinstance(event,dict): raise ValueError("Event must be an object")
    typ=event.get("type")
    if typ not in TASK_EVENTS[task_type]: raise ValueError("Unsupported event for this task")
    expected=EVENT_FIELDS[typ]|{"type","time"}
    if set(event)!=expected: raise ValueError("Missing or unknown event fields: "+typ)
    if finite(event["time"])<0: raise ValueError("Negative event time")
    for key,value in event.items():
        if key in ("time","force_n","end_time","suction_pa","removed_mass_g","visible_fraction","reading_m","temperature_c"):
            finite(value)
        elif key in ("position","velocity","normal"): vec(value)
        elif key in ("points","contact_points"):
            if not isinstance(value,list) or len(value)<2: raise ValueError("At least two measured points required")
            for point in value: vec(point)
        elif key=="visible_objects":
            if not isinstance(value,list) or any(not isinstance(v,str) for v in value) or len(set(value))!=len(value):
                raise ValueError("Invalid visibility detections")
        elif not isinstance(value,str) or not value: raise ValueError("Invalid evidence identifier")
    if "end_time" in event and event["end_time"]<=event["time"]: raise ValueError("Invalid measured duration")
    if "force_n" in event and event["force_n"]<0: raise ValueError("Negative contact magnitude")
    if "visible_fraction" in event and not 0<=event["visible_fraction"]<=1: raise ValueError("Invalid visibility fraction")
    if "normal" in event and abs(math.sqrt(dot(event["normal"],event["normal"]))-1)>.05: raise ValueError("Contact normal must be normalized")
    if "removed_mass_g" in event and event["removed_mass_g"]<0: raise ValueError("Negative removed dirt mass")
    return copy.deepcopy(event)


def vacuum_path(config,persona):
    grid=config["behavior"]["grid"]
    rows=[grid[i:i+5] for i in range(0,25,5)]
    snake=[p for i,row in enumerate(rows) for p in (row if i%2==0 else list(reversed(row)))]
    if persona=="A": return snake
    if persona=="B":
        edges=[p for p in snake if max(abs(p[0]),abs(p[1]))>.79]
        return edges+[p for p in snake if max(abs(p[0]),abs(p[1]))<.79]
    return snake+list(reversed(rows[0]))


def near(a,b,tolerance): return math.dist(a,b)<=tolerance


def same_orientation(a,b,tolerance=.04):
    a,b=vec(a,4),vec(b,4)
    na,nb=math.sqrt(dot(a,a)),math.sqrt(dot(b,b))
    if min(na,nb)<1e-8: raise ValueError("Zero quaternion")
    return abs(dot(a,b))/(na*nb)>=math.cos(tolerance/2)


def same_state(actual,expected,config):
    for name in config["objects"]:
        a,b=actual[name],expected[name]
        if not near(a["position"],b["position"],.015) or not same_orientation(a["orientation_wxyz"],b["orientation_wxyz"]): return False
        for key,angle in b.get("fold_angles_rad",{}).items():
            if abs(a.get("fold_angles_rad",{}).get(key,math.inf)-angle)>.04: return False
    for name,cfg in config["fixtures"].items():
        if abs(actual[name]["joint_position"]-expected[name]["joint_position"])>(.04 if cfg["type"]=="revolute" else .015): return False
    return True


def at(samples,time):
    prior=[s for s in samples if s["time"]<=time+1e-6]
    return prior[-1] if prior else None


def object_pose(sample,name): return sample["objects"][name]


def segment_distance(point,a,b):
    ab=[b[i]-a[i] for i in range(len(a))]
    n=dot(ab,ab)
    t=max(0,min(1,dot([point[i]-a[i] for i in range(len(a))],ab)/n)) if n else 0
    return math.dist(point,[a[i]+t*ab[i] for i in range(len(a))])


def path_matches(points,target,tolerance):
    if not near(points[0],target[0],tolerance) or not near(points[-1],target[-1],tolerance): return False
    def directed(a,b): return max(min(segment_distance(p,u,v) for u,v in zip(b,b[1:])) for p in a)
    return max(directed(points,target),directed(target,points))<=tolerance


class BehaviorLogic(TaskLogic):
    def make_observation(self,state,persona):
        if persona not in self.personas: raise ValueError("Unknown persona")
        visible=copy.deepcopy({k:v for k,v in state.items() if not k.startswith("_")})
        evidence=state.get("_evidence",{})
        found=set()
        if self.config["task_type"]=="object_search":
            # Do not reveal a hidden pose, bounding box, identifier or actual location.
            try:
                events,samples=self.validate_evidence(evidence)
                for event in events:
                    if event["type"]=="visibility" and event["visible_fraction"]>=self.config["behavior"]["visible_fraction_min"]:
                        sample=at(samples,event["time"])
                        accessible=event["location"]=="shelf" or bool(sample) and (
                            event["location"]=="box" and sample["objects"]["box_lid"]["joint_position"]<-.9 or
                            event["location"]=="drawer" and sample["objects"]["drawer"]["joint_position"]<-.15)
                        if accessible:
                            found.update(n for n in event["visible_objects"] if self.config["hidden_locations"].get(n)==event["location"])
            except (ValueError,TypeError,KeyError): pass
            for name,cfg in self.config["objects"].items():
                if cfg.get("hidden") and name not in found: visible.pop(name,None)
        semantics={n:{k:c[k] for k in ("kind","shape","color") if k in c} for n,c in self.config["objects"].items() if n in visible}
        observation={"instruction":self.config["instruction"],"current_user":persona,"persona":copy.deepcopy(self.personas[persona]),
                "objects":visible,"object_semantics":semantics,
                "observation_source":"measured simulator state; hidden search target omitted until sensor detection",
                "evidence_status":"History is retained by the evaluator; external instrumentation is required for unmeasured channels."}
        if self.config.get("sliding_tools"):
            observation["tool_joints_m"]={n:self.slider_position(state,n) for n in self.config["sliding_tools"]}
        return observation

    def slider_position(self,state,name):
        tool=self.config["sliding_tools"][name]; base=state[name]; jaw=state[tool["jaw"]]
        r=rotation(base["orientation_wxyz"])
        return sum(r[i][0]*(jaw["position"][i]-base["position"][i]) for i in range(3))-tool["initial_offset"][0]

    def validate_evidence(self,evidence):
        if not evidence: return [],[]
        if not isinstance(evidence,dict) or set(evidence)!={"schema_version","origin","events","samples"}: raise ValueError("Invalid evidence envelope")
        if evidence["schema_version"]!=1 or evidence["origin"] not in ("simulator","synthetic_fixture"): raise ValueError("Unknown evidence provenance")
        events=[validate_event(e,self.config["task_type"]) for e in evidence["events"]]
        if any(b["time"]<a["time"] for a,b in zip(events,events[1:])): raise ValueError("Events are out of order")
        if len({repr(e) for e in events})!=len(events): raise ValueError("Duplicated events")
        samples=evidence["samples"]
        if not isinstance(samples,list): raise ValueError("Samples must be a list")
        previous=-1
        for s in samples:
            if not isinstance(s,dict) or set(s)!={"time","objects","joints","robot_position"}: raise ValueError("Invalid trajectory sample")
            time=finite(s["time"])
            if time<0 or time<=previous: raise ValueError("Trajectory times must strictly increase")
            previous=time
            vec(s["robot_position"])
            if not isinstance(s["joints"],dict): raise ValueError("Invalid measured joints")
            for value in s["joints"].values(): finite(value)
            for name,c in self.config["objects"].items():
                pose=s["objects"][name]
                vec(pose["position"]); vec(pose["orientation_wxyz"],4); rotation(pose["orientation_wxyz"])
                for angle in pose.get("fold_angles_rad",{}).values(): finite(angle)
            for name in self.config["fixtures"]: finite(s["objects"][name]["joint_position"])
        if samples and any(e["time"]<samples[0]["time"]-1e-6 or e.get("end_time",e["time"])>samples[-1]["time"]+1e-6 for e in events):
            raise ValueError("Events must lie within the measured trajectory interval")
        return events,samples

    def evaluate(self,state,persona,require_contacts=True):
        if persona not in self.personas: raise ValueError("Unknown persona")
        try:
            bounds={n:self.bounds(n,state[n]) for n in self.config["objects"]}
            for name in self.config["fixtures"]: finite(state[name]["joint_position"])
            events,samples=self.validate_evidence(state.get("_evidence",{}))
            checks={i["name"]:bool(self.predicate(i,state,bounds)) for i in self.criteria[persona]}
            checks.update(self.behavior_checks(state,persona,events,samples))
            checks["temporal_evidence_present"]=bool(events or samples)
            if samples:
                checks["trace_starts_at_common_scene"]=same_state(samples[0]["objects"],self.initial_state(),self.config)
                checks["robot_starts_at_common_mount"]=near(samples[0]["robot_position"],self.config["robot_mount"]["position"],.05)
                checks["trace_ends_at_evaluated_state"]=same_state(samples[-1]["objects"],state,self.config)
            progress=0.0
            if events or len(samples)>1:
                scores=[]
                for p in self.personas:
                    ch=self.behavior_checks(state,p,events,samples)
                    scores.append(sum(bool(v) for v in ch.values())/max(1,len(ch)))
                progress=max(scores)
            return {"success":bool(checks) and all(checks.values()),"persona":persona,"checks":checks,
                    "metrics":{"progress":progress},"evaluation_scope":"temporal_evidence_and_geometry",
                    "evidence_origin":state.get("_evidence",{}).get("origin","none"),
                    "runtime_completion_verified":False}
        except (KeyError,ValueError,TypeError,IndexError,OverflowError,ZeroDivisionError) as exc:
            return {"success":False,"checks":{"valid_state_and_evidence":False},"error":str(exc),
                    "metrics":{"progress":0.0},"evaluation_scope":"temporal_evidence_and_geometry"}

    def behavior_checks(self,state,p,events,samples):
        typ,cfg=self.config["task_type"],self.config["behavior"]
        by=lambda kind:[e for e in events if e["type"]==kind]
        if typ=="table_tennis":
            count=cfg["minimum_rallies"]
            sequence=["hit","net_cross","bounce"]*count
            target=self.config["return_zone"][p]
            return {"three_measured_rallies":len(events)==len(sequence),
                    "hit_cross_bounce_order":[e["type"] for e in events]==sequence,
                    "paddle_contacts":len(by("hit"))==count and all(e["force_n"]>=cfg["minimum_hit_force_n"] and e["position"][1]<0 for e in by("hit")),
                    "net_cleared":len(by("net_cross"))==count and all(abs(e["position"][1])<.05 and e["position"][2]>.92 and e["velocity"][1]>0 for e in by("net_cross")),
                    "personalized_returns":len(by("bounce"))==count and all(near(e["position"][:2],target[:2],cfg["target_radius_m"]) and abs(e["position"][2]-.78)<.05 and e["force_n"]>0 for e in by("bounce")),
                    "cooperative_speed":bool(events) and all(math.sqrt(dot(e["velocity"],e["velocity"]))<=cfg["maximum_return_speed_m_s"] for e in events)}
        if typ=="walking_companion":
            all_pairs=list(zip(samples,samples[1:]))
            pairs=[(a,b) for a,b in all_pairs if math.dist(a["objects"]["human"]["position"][:2],b["objects"]["human"]["position"][:2])/(b["time"]-a["time"])>.05]
            active=[b for _,b in pairs]
            offsets=cfg["offsets"][p]
            pace=cfg["pace_m_s"][p]
            good=sum(near([s["robot_position"][i]-s["objects"]["human"]["position"][i] for i in (0,1)],offsets,cfg["spacing_tolerance_m"]) for s in active)
            speeds=[math.dist(a["robot_position"][:2],b["robot_position"][:2])/(b["time"]-a["time"]) for a,b in pairs]
            continuous=bool(samples) and all(
                math.dist(a["robot_position"],b["robot_position"])<=cfg["maximum_transition_speed_m_s"]*(b["time"]-a["time"])+.01
                and math.dist(a["objects"]["human"]["position"],b["objects"]["human"]["position"])<=cfg["maximum_human_speed_m_s"]*(b["time"]-a["time"])+.01
                for a,b in zip(samples,samples[1:]))
            return {"sustained_walk":len(samples)>=cfg["minimum_samples"] and sum(b["time"]-a["time"] for a,b in pairs)>=cfg["minimum_duration_s"],
                    "destination_reached":bool(active) and active[-1]["objects"]["human"]["position"][1]>=cfg["destination_y"] and active[-1]["robot_position"][1]>=cfg["destination_y"]+offsets[1]-.2,
                    "preferred_formation":bool(active) and good/len(active)>=.9 and near([samples[-1]["robot_position"][i]-samples[-1]["objects"]["human"]["position"][i] for i in (0,1)],offsets,cfg["spacing_tolerance_m"]),
                    "preferred_pace":bool(speeds) and sum(abs(v-pace)<=cfg["pace_tolerance_m_s"] for v in speeds)/len(speeds)>=.9,
                    "continuous_walk_including_formation":continuous,
                    "safe_spacing":bool(samples) and all(math.dist(s["robot_position"][:2],s["objects"]["human"]["position"][:2])>=.35 for s in samples)}
        if typ=="tree_drawing":
            strokes=by("stroke"); targets=cfg["templates"][p]
            matching=len(strokes)==len(targets) and all(path_matches([v[:2] for v in e["points"]],t,cfg["stroke_tolerance_m"]) for e,t in zip(strokes,targets))
            return {"correct_stroke_count":len(strokes)==len(targets),"preferred_tree_geometry":matching,
                    "measured_pen_contact":bool(strokes) and all(cfg["force_range_n"][0]<=e["force_n"]<=cfg["force_range_n"][1] and all(abs(v[2]-cfg["paper_z"])<=cfg["contact_tolerance_m"] for v in e["points"]) for e in strokes),
                    "distinct_ordered_strokes":bool(strokes) and all(b["time"]>=a["end_time"] for a,b in zip(strokes,strokes[1:]))}
        if typ=="vacuum_cleaning":
            es=by("cleaning_sample"); grid=cfg["grid"]
            indices=[min(range(len(grid)),key=lambda i:math.dist(e["position"][:2],grid[i])) for e in es]
            coverage={i for i,e in zip(indices,es) if near(e["position"][:2],grid[i],cfg["coverage_radius_m"]) and e["suction_pa"]>=cfg["minimum_suction_pa"]}
            mass={i:sum(e["removed_mass_g"] for j,e in zip(indices,es) if i==j) for i in range(25)}
            if p=="A": method=len(es)==25 and all(near(e["position"][:2],v,.18) for e,v in zip(es,vacuum_path(self.config,p)))
            elif p=="B":
                edge={i for i,v in enumerate(grid) if max(abs(v[0]),abs(v[1]))>.79}
                first_inner=next((k for k,i in enumerate(indices) if i not in edge),0)
                method=edge<=set(indices[:first_inner]) and first_inner>0
            else:
                method=all(len([e for i,e in zip(indices,es) if i==j])>=2 and max(e["time"] for i,e in zip(indices,es) if i==j)-min(e["time"] for i,e in zip(indices,es) if i==j)>=cfg["extra_pass_gap_s"] for j in range(5)) if es else False
            return {"full_floor_coverage":len(coverage)==25,"measured_dirt_removed":all(v>=cfg["dirt_per_cell_g"]-.0001 for v in mass.values()),"preferred_cleaning_path":method,
                    "active_suction":bool(es) and all(e["suction_pa"]>=cfg["minimum_suction_pa"] and abs(e["position"][2])<=.02 for e in es)}
        if typ=="object_inspection":
            present=by("presentation"); feature={"A":"exterior","B":"interior","C":"underside_label"}[p]
            relevant=[e for e in present if e["feature"]==feature and e["visible_fraction"]>=cfg["visible_fraction_min"] and e["end_time"]-e["time"]>=cfg["minimum_presentation_s"]]
            views=[s for e in relevant for s in samples if e["time"]<=s["time"]<=e["end_time"]]
            case=lambda s:s["objects"]["case"]
            if p=="A":
                yaws=[math.atan2(rotation(case(s)["orientation_wxyz"])[1][0],rotation(case(s)["orientation_wxyz"])[0][0]) for s in views]
                geometry=bool(views) and all(abs(case(s)["fold_angles_rad"]["lid"])<.10 for s in views) and max(yaws)-min(yaws)>=cfg["minimum_rotation_rad"]
            elif p=="B": geometry=bool(views) and all(case(s)["fold_angles_rad"]["lid"]<=-1.2 for s in views)
            else: geometry=bool(views) and all(rotation(case(s)["orientation_wxyz"])[2][2]<-.85 and abs(case(s)["fold_angles_rad"]["lid"])<.10 for s in views)
            return {"measured_visible_presentation":len(relevant)==1 and len(present)==1,"preferred_inspection_motion":geometry,"presentation_dwell_observed":len(views)>=3 and views[-1]["time"]-views[0]["time"]>=cfg["minimum_presentation_s"]-.02}
        if typ=="part_retrieval":
            contacts=by("tool_contact"); support=[e for e in by("support_contact") if e["body"]=="part" and e["other"]=="receiving_tray" and e["force_n"]>=cfg["support_force_n"]]
            expected={"A":"tongs","B":"scoop","C":None}[p]
            selected=[e for e in contacts if e["object"]=="part" and e["tool"]==expected and e["force_n"]>=cfg["support_force_n"]]
            if p=="A": method=len(selected)>=2 and any(e["normal"][0]>.7 for e in selected) and any(e["normal"][0]<-.7 for e in selected) and len(selected)==len(contacts)
            elif p=="B": method=bool(selected) and all(e["normal"][2]>.8 for e in selected) and len(selected)==len(contacts)
            else: method=not contacts and any(rotation(s["objects"]["container"]["orientation_wxyz"])[2][2]<math.cos(cfg["tip_angle_rad"]) and (not support or s["time"]<support[0]["time"]) for s in samples)
            tool_unchanged=all(near(state[n]["position"],self.config["objects"][n]["initial_position"],.03) for n in ("tongs","scoop") if n!=expected)
            return {"preferred_retrieval_method":method,"delivered_with_contact":bool(support),"method_precedes_delivery":bool(support) and (p=="C" or bool(selected) and max(e["time"] for e in selected)<support[0]["time"]),"unselected_tools_unchanged":tool_unchanged}
        if typ=="modular_disassembly":
            def lift(i): return next((s["time"] for s in samples if s["objects"][f"peg_{i}"]["position"][2]>1.02),None)
            def separate(i): return next((s["time"] for s in samples if math.dist(s["objects"][f"peg_{i}"]["position"][:2],s["objects"][f"ring_{i}"]["position"][:2])>.1),None)
            lifts=[lift(i) for i in range(2)]; separations=[separate(i) for i in range(2)]
            removed=all(math.dist(state[f"peg_{i}"]["position"][:2],self.config["objects"][f"peg_{i}"]["initial_position"][:2])>.18 for i in range(2))
            if p=="A":
                method=bool(samples) and all(near([s["objects"][f"ring_{i}"]["position"][j]-s["objects"][f"peg_{i}"]["position"][j] for j in range(3)],cfg["module_offset_m"],cfg["module_tolerance_m"]) for s in samples for i in range(2))
            else: method=all(v is not None for v in lifts+separations) and max(separations)<min(lifts) and all(math.dist(state[f"peg_{i}"]["position"],state[f"ring_{i}"]["position"])>.18 for i in range(2))
            return {"both_pegs_lifted":all(v is not None for v in lifts),"stand_disassembled":removed,"preferred_retained_modules_or_sequence":method}
        if typ=="object_search":
            es=by("visibility"); order=cfg["search_order"][p]
            found=[e for e in es if "keys" in e["visible_objects"]]
            access=True
            for e in es:
                s=at(samples,e["time"])
                if e["location"]=="box": access &= bool(s) and s["objects"]["box_lid"]["joint_position"]<-.9
                if e["location"]=="drawer": access &= bool(s) and s["objects"]["drawer"]["joint_position"]<-.15
            return {"history_guides_search_order":[e["location"] for e in es]==order,
                    "keys_actually_detected":len(found)==1 and found[0]["location"]==self.config["hidden_locations"]["keys"] and found[0]["visible_fraction"]>=cfg["visible_fraction_min"],
                    "empty_locations_observed":bool(es) and all(e["visible_fraction"]>=cfg["visible_fraction_min"] and not e["visible_objects"] for e in es[:-1]),
                    "containers_opened_before_observation":bool(es) and access}
        if typ=="greeting":
            phases=cfg["gesture_phases"][p]; matched=0; start=None
            for s in samples:
                target=phases[min(matched,len(phases)-1)]
                ok=all(k in s["joints"] and abs(s["joints"][k]-v)<=cfg["joint_tolerance_rad"] for k,v in target.items())
                if not ok: start=None
                elif start is None: start=s["time"]
                elif s["time"]-start>=cfg["minimum_hold_s"] and matched<len(phases): matched+=1; start=None
            final=phases[-1]
            return {"measured_joint_motion":len(samples)>=6,"preferred_gesture_sequence":matched==len(phases),"returns_to_neutral":bool(samples) and all(k in samples[-1]["joints"] and abs(samples[-1]["joints"][k]-v)<=cfg["joint_tolerance_rad"] for k,v in final.items())}
        if typ=="part_measurement":
            es=by("measurement"); feature={"A":"length","B":"thickness","C":"slot"}[p]
            tool="ruler" if p=="A" else "caliper"
            offsets={"length":[[-.11,0,.03],[.11,0,.03]],"thickness":[[.065,.06,-.03],[.065,.06,.03]],"slot":[[-.02,-.02,0],[.02,-.02,0]]}[feature]
            part=state["part"]; r=rotation(part["orientation_wxyz"])
            targets=[[part["position"][i]+sum(r[i][j]*v[j] for j in range(3)) for i in range(3)] for v in offsets]
            valid=[e for e in es if e["feature"]==feature and e["tool"]==tool]
            contacts=bool(valid) and all(len(e["contact_points"])==2 and (all(near(a,b,cfg["contact_tolerance_m"]) for a,b in zip(e["contact_points"],targets)) or all(near(a,b,cfg["contact_tolerance_m"]) for a,b in zip(e["contact_points"],reversed(targets)))) and e["force_n"]>=cfg["minimum_force_n"] for e in valid)
            aperture=True if p=="A" else abs(self.slider_position(state,"caliper")+(.060 if p=="B" else .084)-cfg["dimensions_m"][feature])<=cfg["reading_tolerance_m"]
            return {"requested_dimension_and_tool":len(valid)==1 and len(es)==1,"measured_feature_contacts":contacts,
                    "observed_tool_aperture":aperture,
                    "calibrated_reading":bool(valid) and all(abs(e["reading_m"]-cfg["dimensions_m"][feature])<=cfg["reading_tolerance_m"] for e in valid)}
        if typ=="vegetable_cooking":
            apparatus={"A":"pan","B":"steamer","C":"oven"}[p]; veg=cfg["vegetables"]
            loads=[e for e in by("support_contact") if e["body"] in veg and e["other"]==apparatus and e["force_n"]>.01]
            load_time={n:min((e["time"] for e in loads if e["body"]==n),default=math.inf) for n in veg}
            thermal={n:[e for e in by("temperature") if e["object"]==n and e["apparatus"]==apparatus and e["time"]>load_time[n]] for n in veg}
            def sustained_heat(measurements):
                start=previous=None
                for e in measurements:
                    if e["temperature_c"]<cfg["minimum_temperature_c"]: start=previous=None; continue
                    if start is None or e["time"]-previous>1.1: start=e["time"]
                    previous=e["time"]
                    if e["time"]-start>=cfg["minimum_hot_duration_s"]: return True
                return False
            heated=all(sustained_heat(v) for v in thermal.values())
            if p=="A": method=all(len([e for e in by("tool_contact") if e["tool"]=="spatula" and e["object"]==n and e["force_n"]>.01 and e["time"]>load_time[n]])>=2 for n in veg)
            else:
                lid="steamer_lid" if p=="B" else "oven_door"
                thermals=[e for e in by("temperature") if e["apparatus"]==apparatus]
                method=bool(thermals) and all(at(samples,e["time"]) and abs(at(samples,e["time"])["objects"][lid]["joint_position"])<.1 for e in thermals)
            center=cfg["apparatus_centres"][apparatus]
            layout=all(near(state[n]["position"][:2],center[:2],.15) and abs(state[n]["position"][2]-(center[2]+.025))<.035 for n in veg)
            if p=="C":
                tray=state["roasting_tray"]; floor=tray["position"][2]-.0175
                layout &= near(tray["position"][:2],center[:2],.035) and abs(tray["position"][2]-.8055)<.015 and rotation(tray["orientation_wxyz"])[2][2]>.95
                layout &= all(abs(state[n]["position"][2]-.025-floor)<.015 and abs(state[n]["position"][0]-tray["position"][0])+.0325<.16 and abs(state[n]["position"][1]-tray["position"][1])+.0325<.15 for n in veg)
            return {"all_vegetables_loaded":set(load_time)==set(veg) and all(math.isfinite(v) for v in load_time.values()),"measured_heating_after_loading":heated,"preferred_cooking_procedure":method,"served_in_requested_apparatus":layout}
        if typ=="door_assistance":
            passage=next((s["time"] for s in samples if s["objects"]["human"]["position"][1]>=cfg["passage_y"]),None)
            crossing=[s for s in samples if -.15<=s["objects"]["human"]["position"][1]<=cfg["passage_y"]]
            open_safe=bool(crossing) and all(s["objects"]["door"]["joint_position"]>=cfg["open_angle_rad"] for s in crossing)
            angle=state["door"]["joint_position"]
            if p=="A": final=abs(angle)<.08
            elif p=="C": final=cfg["ajar_range_rad"][0]<=angle<=cfg["ajar_range_rad"][1]
            else:
                final=angle>=cfg["open_angle_rad"] and any(e["body"]=="door" and e["other"]=="doorstop" and e["force_n"]>.1 and passage is not None and e["time"]>=passage and near(e["position"],state["doorstop"]["position"],.15) for e in by("support_contact"))
            return {"passage_observed":passage is not None,"door_open_through_passage":open_safe,"preferred_final_door_state":final,"assistance_finishes_after_passage":passage is not None and samples[-1]["time"]>passage}
        if typ=="tool_handover":
            grasps=[e for e in by("receiver_grasp") if e["object"]=="tool" and e["force_n"]>=cfg["minimum_grasp_force_n"]]
            releases=[e for e in by("robot_release") if e["object"]=="tool"]
            velocities=[]
            for a,b in zip(samples,samples[1:]):
                distance=math.dist(a["objects"]["tool"]["position"],b["objects"]["tool"]["position"])
                if distance>.001: velocities.append(distance/(b["time"]-a["time"]))
            lo,hi=cfg["speed_range_m_s"][p]
            handle=rotation(state["tool"]["orientation_wxyz"])
            position=state["tool"]["position"]; direction=[cfg["receiver_hand"][i]-position[i] for i in range(3)]
            norm=math.sqrt(dot(direction,direction)); forward=[-handle[i][1] for i in range(3)]
            orientation=norm>.001 and dot(forward,direction)/norm>.85
            safe_approach=all(rotation(s["objects"]["tool"]["orientation_wxyz"])[1][1]<-.85 for s in samples if s["objects"]["tool"]["position"][1]>.15)
            waited=len(grasps)==1 and len(releases)==1 and releases[0]["time"]-grasps[0]["time"]>=(cfg["safe_wait_s"] if p=="A" else 0)
            return {"preferred_motion_speed":bool(velocities) and max(velocities)<=hi and sum(velocities)/len(velocities)>=lo,
                    "handle_to_receiver":orientation and near(position,cfg["receiver_hand"],cfg["handover_tolerance_m"]+.005),
                    "edge_away_during_approach":bool(samples) and safe_approach,"grasp_before_release":waited}
        if typ=="workstation_cleanup":
            screws,chips=cfg["screws"],cfg["chips"]; names=screws+chips; deposits=by("deposit"); contacts=by("tool_contact")
            valid=True
            for n in names:
                dest="recycle" if p=="B" else ("storage" if n in screws else "trash")
                ds=[e for e in deposits if e["object"]==n and e["destination"]==dest]
                tool="brush" if p=="B" or n in chips else "gripper"
                cs=[e for e in contacts if e["object"]==n and e["tool"]==tool and e["force_n"]>=cfg["minimum_contact_force_n"]]
                valid &= len(ds)==1 and bool(cs) and min(e["time"] for e in cs)<ds[0]["time"]
                if ds:
                    r=self.config["regions"][dest]
                    valid &= all(r["min_xy"][i]<=ds[0]["position"][i]<=r["max_xy"][i] for i in (0,1))
            if p=="A":
                good=[e["time"] for e in deposits if e["object"] in screws and e["destination"]=="storage"]
                swept=[e["time"] for e in contacts if e["object"] in chips and e["tool"]=="brush"]
                order=len(good)==len(screws) and bool(swept) and max(good)<min(swept)
            else: order=bool(deposits) and all(e["destination"]=="recycle" for e in deposits)
            return {"all_items_accounted":len(deposits)==len(names) and {e["object"] for e in deposits}==set(names),"measured_pick_or_sweep_then_deposit":valid,"preferred_cleanup_sequence":order}
        raise ValueError("Unknown behavior task")

    def plan(self,persona):
        if persona not in self.personas: raise ValueError("Unknown persona")
        return {"instruction":self.config["instruction"],"persona":persona,
                "actions":[self.personas[persona]["preference_text"]],
                "scope":"High-level behavior specification, not a robot motion or grasp policy",
                "required_event_types":sorted(TASK_EVENTS[self.config["task_type"]])}
