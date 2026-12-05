"""Build the historical bank/query cardinalities from real lift receipts, not invented experience."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from common import BANK,HERE,OBJECTS,OLD,P,read,save,sha

SPEC=HERE/"retrieval116.json"
def collect(d):
    import pybullet as b
    from collect import Scene
    c=read(SPEC); keys=[s["id"] for s in P["objects"]]
    extra=sorted(keys,key=lambda k:hashlib.sha256((c["protocol"]+"/"+k).encode()).digest())[:5]
    d.mkdir(parents=True); images=d/"images";images.mkdir()
    save(d/"freeze.json",dict(protocol=c,source_sha256=sha(Path(__file__)),config_sha256=sha(SPEC),
         seed_bank_sha256=sha(BANK/"experience.json"),original_collect_sha256=sha(OLD/"collect.py"),extra_ids=extra))
    trials={}; samples={}
    b.connect(b.DIRECT)
    try:
        for split,ids in [("bank_c",extra),("held_out",keys)]:
            for obj in ids:
                key=f"{obj}/{split}"; v=c[split]
                env=Scene(P,OBJECTS[obj],v)
                samples[key]=env.render(images/(key.replace("/","__")+".png"))
                for sk,skill in P["skills"].items():
                    env=Scene(P,OBJECTS[obj],v)
                    trials[f"{key}/{sk}"]=env.try_skill(skill)
            print("collected",split,len(ids)*4,flush=True)
    finally:b.disconnect()
    save(d/"samples.json",samples);save(d/"new_trials.json",trials)
    save(d/"label_lock.json",dict(samples_sha256=sha(d/"samples.json"),trials_sha256=sha(d/"new_trials.json"),
         query_relevant={o:[sk for sk in P["skills"] if trials[f"{o}/held_out/{sk}"]["physical_success"]] for o in keys}))

def measure(d,clip):
    import torch
    from agentic_rag_vlm.visual import CLIPVisualEncoder
    torch.set_num_threads(4);enc=CLIPVisualEncoder(clip,device="cpu")
    samples=read(d/"samples.json"); names=list(samples)
    xs=np.concatenate([enc.encode([d/samples[k]["image"] for k in names[j:j+4]]) for j in range(0,len(names),4)])
    save(d/"features.json",dict(space=enc.embedding_space,label_lock_sha256=sha(d/"label_lock.json"),vectors={
        k:v.tolist() for k,v in zip(names,xs,strict=True)}))

def compute(d,*,write_bank=False):
    from agentic_rag_vlm.experience import ExperienceStore
    from agentic_rag_vlm.retrieval import HAARetriever
    f=read(d/"freeze.json");t=read(d/"new_trials.json"); lock=read(d/"label_lock.json")
    assert sha(Path(__file__))==f["source_sha256"] and sha(SPEC)==f["config_sha256"]
    assert sha(BANK/"experience.json")==f["seed_bank_sha256"] and sha(OLD/"collect.py")==f["original_collect_sha256"]
    assert sha(d/"samples.json")==lock["samples_sha256"] and sha(d/"new_trials.json")==lock["trials_sha256"]
    z=read(d/"features.json"); assert z["label_lock_sha256"]==sha(d/"label_lock.json")
    v=z["vectors"]; samples=read(d/"samples.json")
    assert len(t)==68 and len(samples)==len({q["image_sha256"] for q in samples.values()})==len(v)==17
    for k,r in samples.items():
        assert sha(d/r["image"])==r["image_sha256"]
        for sk in P["skills"]:
            row=t[f"{k}/{sk}"]; run=best=0; rule=P["retention"]
            for _,dz,dual in row["hold"]:
                run=run+1 if dz>=rule["minimum_final_object_rise_m"] and dual else 0
                best=max(best,run)
            ok=(len(row["hold"])==rule["hold_steps"] and run>0 and best>=rule["minimum_consecutive_bilateral_hold_steps"]
                and all(p["status"]=="completed" and p["residual_m"]<=rule["max_pick_tcp_residual_m"] for p in row["phases"].values())
                and set(row["phases"])=={"approach","descend","close","lift"})
            assert ok==row["physical_success"]
    store=ExperienceStore.load(BANK/"experience.json"); assert len(store.records)==96 and store.embedding_space==z["space"]
    for source in f["extra_ids"]:
        info=OBJECTS[source];key=f"{source}/bank_c"
        for sk,skill in P["skills"].items():
            k=f"{key}/{sk}";s=samples[key]
            store.add(dict(id=hashlib.sha256((f["protocol"]["protocol"]+"/"+k).encode()).hexdigest()[:12]+":"+k,
                **{f:info[f] for f in ["category","superclass","material","fragility","region"]},
                affordance_type=info["type"],strategy=dict(id=sk,**skill,synergy="power",approach="top",
                force_n=P["force_limit_n_per_finger"],aperture_m=P["full_aperture_m"]),outcome=int(t[k]["physical_success"]),
                visual_embedding=v[key],provenance=dict(domain=store.domain,source_episode=k,
                evidence_kind="panda_lift_and_hold",observation_image=s["image"],image_sha256=s["image_sha256"],
                source_result_path="new_trials.json",source_result_sha256=lock["trials_sha256"],label_scope="lift_retention_only")))
    assert len(store.records)==116
    if write_bank:
        if (d/"experience116.json").exists(): raise FileExistsError(d/"experience116.json")
        store.save(d/"experience116.json")
    else: assert ExperienceStore.load(d/"experience116.json").records==store.records
    methods=f["protocol"]["methods"]; query={}
    for source,labels in lock["query_relevant"].items():
        info=OBJECTS[source]; key=f"{source}/held_out"
        assert labels==[sk for sk in P["skills"] if t[f"{key}/{sk}"]["physical_success"]]
        x=np.asarray(v[key]);target=SimpleNamespace(name=source,affordance_type=info["type"],**{
            f:info[f] for f in ["category","superclass","material","fragility","region"]})
        rec={r["id"]:r for r in store.records}
        gates={k:(1 if r["category"]==target.category else .5) for k,r in rec.items()
               if r["category"]==target.category or r["superclass"]==target.superclass}
        pool=sorted(gates,key=lambda k:(-gates[k],k))[:30];scores={}
        for k in pool:
            r=rec[k];a=.5*(target.affordance_type==r["affordance_type"])+.2*(target.material==r["material"])+.15*(
                1-abs(target.fragility-r["fragility"]))+.15*(target.region==r["region"])
            y=np.asarray(r["visual_embedding"]);cos=float(np.clip(x@y/(np.linalg.norm(x)*np.linalg.norm(y)),-1,1))
            prior=1 if r["outcome"] else .7
            scores[k]={"HAA":(.2*gates[k]+.4*a+.4*cos)*prior if a>=.3 else None,"CLIP":cos,"CLIP+outcome":cos*prior}
        ranks={m:sorted([k for k in pool if scores[k][m] is not None],key=lambda k:(-scores[k][m],k)) for m in methods}
        actual=HAARetriever(store).retrieve(target,x,embedding_space=store.embedding_space)
        assert [r["card_id"] for r in actual.ranked_cards]==ranks["HAA"][:3]
        result={}
        for m,order in ranks.items():
            hits=[rec[k]["strategy"]["id"] in labels for k in order]
            rank=next((i for i,h in enumerate(hits,1) if h),0)
            result[m]=dict(top1=hits[0],hit3=any(hits[:3]),slots3=sum(hits[:3]),reciprocal_rank=1/rank if rank else 0.,
                    catalog_type_match=rec[order[0]]["affordance_type"]==target.affordance_type)
        query[source]=dict(relevant=labels,orders=ranks,metrics=result)
    totals={m:{col:sum(r["metrics"][m][col] for r in query.values()) for col in query[source]["metrics"][m]} for m in methods}
    return dict(cards=len(store.records),queries=len(query),extra_trials=len(t),totals=totals,query_details=query,
                note="Count totals; reciprocal_rank is a sum, divide by 12 for MRR. slots3 denominator=36.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["collect","rank","verify"]);p.add_argument("output",type=Path);p.add_argument("--clip",type=Path)
    a=p.parse_args();d=a.output
    if a.stage=="collect":collect(d)
    elif a.stage=="rank":measure(d,a.clip);save(d/"results.json",compute(d,write_bank=True))
    else:
        assert compute(d)==read(d/"results.json")
        print("116 source cards, 12 fresh queries, 68 new lift receipts and all rankings verified.")
