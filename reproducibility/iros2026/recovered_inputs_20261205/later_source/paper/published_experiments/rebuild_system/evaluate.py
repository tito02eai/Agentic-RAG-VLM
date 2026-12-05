"""Score locked proposals with an analytical endpoint, keeping failure and tie rows."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np

from common import C, HERE, OBJECTS, P, read, save, sha
from policy import relation
from agentic_rag_vlm.quality import QualityFactors,evaluate_quality
from agentic_rag_vlm.memory import EpisodicMemory
from agentic_rag_vlm.recovery import FailureType,recover

def assess(m, nominal, asset, force, aperture, ingress, dest):
    # Rays measure opposing surfaces; no intersection is a failed grasp, not a missing trial.
    span=m["width_m"]; align=m["contact_alignment"]; gap=m["clearance_m"][ingress]
    span_ok=span is not None and .001<span<=aperture
    secure_force=asset["mass"]*9.81*C["force_safety_factor"]/(2*C["friction"]*max(align,.01))
    max_force=C["max_force_n"]*(1-.67*nominal["fragility"])
    factors=QualityFactors(max(0.,1-m["pick"]["residual_m"]/.02),
        0. if span is None else max(0.,1-max(0.,span-aperture)/.02),
        min(1.,force/secure_force,max_force/force),align,
        min(1.,max(0.,gap)/.015),1-min(.5,.25*asset["dims"][2]/max(asset["dims"][:2])),
        min(1.,force/secure_force)*align if span_ok else 0.)
    q=evaluate_quality(factors,factor_threshold=C["quality_factor_min"],success_threshold=C["quality_min"])
    checks={"pick_ik":m["pick"]["reachable"],"lift_ik":m["lift"]["reachable"],
            "place_ik":not dest or m["place"]["reachable"],"collision_free":gap>=C["minimum_clearance_m"],
            "opposing_surfaces":m["bilateral_ray"],"jaw_span":span_ok,"hold":force>=secure_force,
            "safe_force":force<=max_force,"quality":q.success}
    failures=["unreachable_pose","unreachable_pose","unreachable_pose","collision","orientation",
              "width_mismatch","slip","force_damage","orientation"]
    failure=next((f for f,ok in zip(failures,checks.values()) if not ok),None)
    return dict(success=all(checks.values()),failure=failure,checks=checks,score=q.score,
                factors=asdict(q.factors),below=list(q.below_threshold),gap_m=gap)

def semantic(o,s,m,force,ingress,skill):
    target=o["target"]; task=s["task"]; gap=m["clearance_m"][ingress]
    if task in ("IT_cup_vase","IT_phone_glass"): return gap>=.012 and force<=12
    if task=="IT_ball_box": return gap>=.012
    if task=="IT_tool":
        # Proxy handle is centered at +0.19w, length 0.39w; boundary is excluded.
        return -.005<P["skills"][skill]["offset_x_width"]<.385 and m["bilateral_ray"]
    return True

def episode(s,mode,obs,geo,proposals):
    graph=mode not in ("no_graph","heuristic","vlm_only","sg_none")
    constraints=graph and mode!="sg_readonly"
    rag=mode not in ("heuristic","no_retrieval","vlm_only")
    retries=mode not in ("no_recovery","vlm_only")
    use_memory=mode not in ("no_memory","heuristic","vlm_only")
    profile="both" if graph and rag else "rag" if rag else "graph" if graph else "bare"
    memory=EpisodicMemory(); completed=[]; steps=[]
    for i,target in enumerate(s["targets"]):
        key=f"{s['id']}_{i}"; o=obs[key]; spec=OBJECTS[target]; asset=s["objects"][target]
        plan=proposals[key][profile] if mode!="heuristic" else None
        ranks=([C["skills"][j] for j in sorted(range(4),key=lambda j:-plan["scores"][j])]
               if plan else (["center_x","center_y","edge_x","edge_y"] if asset["dims"][0]<asset["dims"][1]
                             else ["center_y","center_x","edge_x","edge_y"]))
        skill=ranks[0]
        force=C["force_n"] if plan else 6.+10*(1-spec["fragility"])
        aperture=C["aperture_m"]
        ingress="front"; near=relation(o,s) if graph else []
        if constraints and near:
            ingress="away"
            if any(OBJECTS[n]["fragility"]>=.7 and dist<=.10 for n,dist in near): force*=.8
        mem=memory.get(spec["category"]) if use_memory else None
        if mem:
            skill=mem.strategy["skill"]; force=mem.strategy["force_n"]; aperture=mem.strategy["aperture_m"]
        attempts=[]
        for n in range(1,C["max_attempts"]+1):
            m=geo[key][skill]; out=assess(m,spec,asset,force,aperture,ingress,o["destination"])
            attempts.append(dict(skill=skill,force_n=force,aperture_m=aperture,ingress=ingress,
                           constraint_ok=semantic(o,s,m,force,ingress,skill),**out))
            if out["success"] or not retries or n==C["max_attempts"] or not out["checks"]["safe_force"]: break
            dec=recover(dict(force_n=force,aperture_m=aperture),FailureType(out["failure"]),n,
                        rng=np.random.default_rng(s["seed"]+101*i+n))
            attempts[-1]["response"]=dec.action
            force=min(C["max_force_n"],dec.corrected_strategy["force_n"])
            aperture=min(C["aperture_m"],dec.corrected_strategy["aperture_m"])
            if n==1 and out["failure"]=="collision": ingress="away"
            if n>=2:
                used={a["skill"] for a in attempts}
                skill=next((v for v in ranks if v not in used),skill)
        steps.append(dict(key=key,proposal_profile=profile if plan else None,
                          memory_source=mem.source_episode if mem else None,attempts=attempts))
        if not out["success"]: break
        completed.append(target)
        if use_memory: memory.put(spec["category"],dict(skill=skill,force_n=force,aperture_m=aperture),out["score"],key)
    return dict(id=s["id"],mode=mode,steps=steps,completed=completed,success=completed==s["targets"],
                all_constraints=all(a["constraint_ok"] for step in steps for a in step["attempts"]))

def summarize(rows):
    result={}
    for r in rows:
        cat=r["id"].split("_")[0]; mode=r["mode"]
        for cat1 in (cat,"all"):
            c=result.setdefault(mode,{}).setdefault(cat1,Counter())
            c.update(n=1,success=int(r["success"]),attempts=sum(len(v["attempts"]) for v in r["steps"]),
                     all_constraints=int(r["all_constraints"]),
                     memory_hits=sum(v["memory_source"] is not None for v in r["steps"]))
    return result

def main(d):
    frozen=read(d/"freeze.json")
    for f in ["protocol.json","common.py","policy.py","evaluate.py","scenes.py"]:
        assert frozen["hashes"][f]==sha(HERE/f),f
    states=read(d/"states.json"); obs=read(d/"observations.json"); geo=read(d/"evaluator_geometry.json")
    model=read(d/"vlm.json"); proposals=model["rows"]; assert set(geo)==set(proposals)==set(obs)
    for k,o in obs.items():
        assert set(proposals[k])=={"bare","graph","rag","both"}
        assert all(v["image_sha256"]==sha(d/"images"/(k+".png")) for v in proposals[k].values())
    rows=[]; sg=[]; ood=[]; start=time.perf_counter()
    for s in states:
        if s["task"].startswith("OOD"):
            ood.append(episode(s,"full",obs,geo,proposals)); continue
        arms={m:episode(s,m,obs,geo,proposals) for m in C["modes"]}
        a=arms["full"]["steps"][0]["attempts"][0]; b=arms["no_recovery"]["steps"][0]["attempts"][0]
        assert {k:v for k,v in a.items() if k!="response"}==b,"first proposal differs"
        rows.extend(arms.values())
        if s["task"].startswith("IT"):
            # Table V: reuse no graph/full in this new protocol, not historical denominators.
            sg.extend([arms["no_graph"],episode(s,"sg_readonly",obs,geo,proposals),arms["full"]])
    assert len(rows)==2520 and len(sg)==360 and len(ood)==90
    table=summarize(rows)
    pairs={}
    for cat in ["SG","IT","LH"]:
        base={r["id"]:r for r in rows if r["mode"]=="no_recovery" and r["id"].startswith(cat)}
        dif=Counter()
        for r in rows:
            if r["mode"]=="full" and r["id"] in base:
                dif["both" if r["success"] and base[r["id"]]["success"] else "rescued" if r["success"]
                    else "lost" if base[r["id"]]["success"] else "neither"]+=1
        pairs[cat]=dif
    save(d/"episodes.json",rows);save(d/"graph_episodes.json",sg);save(d/"ood_episodes.json",ood)
    save(d/"summary.json",dict(kind="independent_analytical_reimplementation",table_ii=table,
        table_iii_pairs=pairs,table_v=summarize(sg),ood={task:sum(r["success"] for r in ood if r["id"].startswith(task))
        for task in ["OOD_id","OOD_near","OOD_far"]},ood_n_per_group=30,
        scoring_wall_s=time.perf_counter()-start,timing_note="cached proposal and geometry replay, NOT end-to-end trial timing"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);main(p.parse_args().output)
