"""Verify denominators, raw times and successes; count rather than hide batch-mode differences."""
import argparse
from collections import Counter
import math
from pathlib import Path
from common import C,read,save,sha

def check(d):
    timing=d/"warm_online_30_per_task.json"; data=read(timing)
    states={s["id"]:s for s in read(d/"states.json") if not s["task"].startswith("OOD")}
    records=data["episodes"]; arms={(r["episode"]["id"],r["episode"]["mode"]):r for r in records}
    batched={(r["id"],r["mode"]):r for r in read(d/"episodes.json")}
    assert len(arms)==len(records)==720
    first_diffs=Counter(); terminal_diffs=Counter()
    for key in states:
        on,off=[arms[key,arm] for arm in ("full","no_recovery")]
        first_diffs["same" if on["model_calls"][0]["choice"]==off["model_calls"][0]["choice"] else "different"]+=1
        for r in (on,off):
            ep=r["episode"]; assert math.isfinite(r["wall_s"]) and r["wall_s"]>0
            assert [t["key"] for t in ep["steps"]]==[x["key"] for x in r["model_calls"]]
            assert ep["success"]==(ep["completed"]==states[key]["targets"])
            assert all(m["choice"]==m["scores"].index(max(m["scores"])) for m in r["model_calls"])
            terminal_diffs["same" if batched[key,ep["mode"]]["success"]==ep["success"] else "different"]+=1
    for mode,stats in data["stats"].items():
        for cat,c in stats.items():
            sel=[r for r in records if r["episode"]["id"].startswith(cat) and r["episode"]["mode"]==mode]
            assert len(sel)==c["n"] and sum(r["episode"]["success"] for r in sel)==c["success"]
            assert math.isclose(c["mean_wall_s"],sum(r["wall_s"] for r in sel)/len(sel),rel_tol=1e-12)
    save(d/"warm_online_audit.json",dict(source_sha256=sha(timing),timed_episodes=720,excluded_warmups=data["warmups"],
                       pair_first_choices=first_diffs,terminal_vs_batched=terminal_diffs))
    print("Verified 720 timed analytical endpoints:",dict(first_diffs),dict(terminal_diffs))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);check(p.parse_args().output)
