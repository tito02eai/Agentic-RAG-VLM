"""Five newly seeded repetitions. Denominators across seeds are never pooled with archive data."""
import argparse
import math
from pathlib import Path
import statistics
from common import C, HERE, read, save, sha

SEEDS=[30112026,30212026,30312026,30412026,30512026]
def path(i):
    return HERE/"evidence"/("paired_v1" if i==0 else f"repeat_{i+1}")

def main(stage):
    if stage=="prepare":
        import scenes
        assert C["base_seed"]==SEEDS[0]
        save(HERE/"evidence"/"repetition_lock.json",dict(seeds=SEEDS,source=sha(Path(__file__)),
             scope="same 7 arms and graph profiles each repetition; independent newly generated perturbed states"))
        for i in range(1,5):
            C["base_seed"]=SEEDS[i]; scenes.run(path(i))
    elif stage=="aggregate":
        assert read(HERE/"evidence"/"repetition_lock.json")["seeds"]==SEEDS
        from audit import check
        seen=set(); counts=[]
        for i,seed in enumerate(SEEDS):
            d=path(i);check(d)
            assert read(d/"freeze.json")["protocol"]["base_seed"]==seed
            cohort={s["seed"] for s in read(d/"states.json")}
            assert not seen.intersection(cohort);seen.update(cohort)
            counts.append({m:v["all"]["success"] for m,v in read(d/"summary.json")["table_ii"].items()})
        aggregates={}
        for mode in C["modes"]:
            rates=[100*v[mode]/360 for v in counts]; mu=statistics.mean(rates); sd=statistics.stdev(rates)
            delta=2.776445105*sd/math.sqrt(5)
            aggregates[mode]=dict(mean_percent=mu,sample_sd_pp=sd,t4_95_ci_of_seed_mean=[mu-delta,mu+delta])
        save(HERE/"evidence"/"five_runs.json",dict(seeds=SEEDS,completed_per_360=counts,
             repeat_statistics=aggregates,notes="new seeds only; interval describes this reconstruction, not the original paper"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","aggregate"]);main(p.parse_args().stage)
