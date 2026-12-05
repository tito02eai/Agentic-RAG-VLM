"""Independent stdlib-only audit, including grouping, failed prefixes and paired switches."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(d):
    protocol=read(d/"freeze.json")["protocol"]; states=read(d/"states.json")
    obs=read(d/"observations.json"); geom=read(d/"evaluator_geometry.json")
    vlm=read(d/"vlm.json"); ranks=read(d/"retrieval.json")["rows"]; s=read(d/"summary.json")
    rows=read(d/"episodes.json"); graphs=read(d/"graph_episodes.json"); ood=read(d/"ood_episodes.json")
    directory={row["id"]:row for row in states}
    assert len(directory)==len(set(r["seed"] for r in states))==450
    assert len(obs)==len(geom)==len(vlm["rows"])==len(ranks)==570
    m=protocol["modes"]; indexed={(r["mode"],r["id"]):r for r in rows}
    assert len(indexed)==len(rows)==2520
    assert len({(r["mode"],r["id"]) for r in graphs})==len(graphs)==360
    assert len({r["id"] for r in ood})==len(ood)==90
    assert set(r["id"] for r in ood).isdisjoint(r["id"] for r in rows)
    for key,o in obs.items():
        h=digest(d/"images"/(key+".png"))
        assert h==o["image_sha256"] and digest(d/"images"/(key+"_crop.png"))==o["crop_sha256"]
        assert set(vlm["rows"][key])=={"bare","graph","rag","both"}
        for row in vlm["rows"][key].values():
            a=row["scores"]
            assert len(a)==4 and all(math.isfinite(v) for v in a)
            assert row["image_sha256"]==h and row["choice"]==a.index(max(a))
    for r in [*rows,*graphs,*ood]:
        src=directory[r["id"]]; completed=[]
        for i,step in enumerate(r["steps"]):
            assert step["key"]==f"{r['id']}_{i}"
            o=obs[step["key"]]; assert o["target"]==src["targets"][i]
            assert 1<=len(step["attempts"])<=protocol["max_attempts"]
            for n,a in enumerate(step["attempts"]):
                assert a["success"]==all(a["checks"].values())
                assert a["checks"]["quality"]==(a["score"]>=protocol["quality_min"] and
                        all(v>=protocol["quality_factor_min"] for v in a["factors"].values()))
                assert not a["success"] or n==len(step["attempts"])-1
            if step["attempts"][-1]["success"]: completed.append(o["target"])
            else: assert i==len(r["steps"])-1
        assert r["completed"]==completed and r["success"]==(src["targets"]==completed)
    for mode in m:
        for task in protocol["tasks"]:
            assert {r["id"] for r in rows if r["mode"]==mode and directory[r["id"]]["task"]==task}=={
                    f"{task}_{i:02d}" for i in range(30)}
        subset=[r for r in rows if r["mode"]==mode]
        for cat in ("SG","IT","LH","all"):
            a=[r for r in subset if cat=="all" or r["id"].startswith(cat)]
            ref=s["table_ii"][mode][cat]
            assert len(a)==ref["n"] and sum(r["success"] for r in a)==ref["success"]
    for r in rows:
        if r["mode"]!="no_recovery": continue
        full=indexed["full",r["id"]]
        for a,b in zip(r["steps"],full["steps"]):
            assert len(a["attempts"])==1
            assert a["attempts"][0]=={k:v for k,v in b["attempts"][0].items() if k!="response"}
            if not a["attempts"][0]["success"]: break
        assert not r["success"] or full["success"]
    for cat in ("SG","IT","LH"):
        tally=Counter()
        for r in rows:
            if r["mode"]=="full" and r["id"].startswith(cat):
                x,y=r["success"],indexed["no_recovery",r["id"]]["success"]
                tally["both" if x and y else "rescued" if x else "lost" if y else "neither"]+=1
        assert tally==s["table_iii_pairs"][cat]
    for mode in ("no_graph","sg_readonly","full"):
        subset=[r for r in graphs if r["mode"]==mode]
        assert len(subset)==120
        for row in subset:
            if mode!="sg_readonly": assert row==indexed[mode,row["id"]]
        counts=s["table_v"][mode]["IT"]
        assert counts["success"]==sum(r["success"] for r in subset)
        assert counts["all_constraints"]==sum(all(a["constraint_ok"] for step in r["steps"] for a in step["attempts"]) for r in subset)
    for task in s["ood"]:
        assert sum(r["success"] for r in ood if r["id"].startswith(task))==s["ood"][task]
    print("Verified 360 paired primary states x 7 arms, 120 x 3 graph comparisons, 90 auxiliary cases and 570 image/proposal bindings.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);check(p.parse_args().output)
