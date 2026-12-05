"""Warm complete decision and analytical evaluation on frozen images, no cached model scores.

Execution time excludes setup, image capture, and any motor motion; there is no
physics stepping in this analytical task. Workers speak one JSON request per line.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

from common import BANK,C,HERE,OBJECTS,P,read,save

def serve(a):
    obs=read(a.output/"observations.json"); states={s["id"]:s for s in read(a.output/"states.json")}
    if a.service=="geom":
        import pybullet as b
        from scenes import World
        b.connect(b.DIRECT)
    else:
        import torch
        from agentic_rag_vlm.experience import ExperienceStore
        from agentic_rag_vlm.retrieval import HAARetriever
        from agentic_rag_vlm.visual import CLIPVisualEncoder
        torch.set_num_threads(4)
        enc=CLIPVisualEncoder(a.clip,device="cpu"); store=ExperienceStore.load(BANK/"experience.json")
        assert enc.embedding_space==store.embedding_space
        retriever=HAARetriever(store)
    print("READY",flush=True)
    current=None
    for line in sys.stdin:
        q=json.loads(line); k=q["key"]; o=obs[k]; obj=o["target"]
        if a.service=="geom":
            if current!=(q["tag"],k):
                world=World(states[o["scene"]])
                for n in set(world.ids)-set(o["remaining"]): b.removeBody(world.ids.pop(n))
                current=q["tag"],k
            value=world.measure(obj,P["skills"][q["skill"]],o["destination"])
        else:
            spec=OBJECTS[obj]
            target=SimpleNamespace(name=obj,affordance_type=spec["type"],**{f:spec[f] for f in
                                      ["category","superclass","material","fragility","region"]})
            vec=enc.encode([a.output/"images"/(k+"_crop.png")])[0]
            result=retriever.retrieve(target,vec,embedding_space=store.embedding_space)
            value=[dict(skill=c["strategy"]["id"],outcome=c["outcome"]) for c in result.ranked_cards]
        print(json.dumps(value),flush=True)

def work(a):
    from contextlib import ExitStack
    import numpy as np
    from PIL import Image
    import torch
    from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
    from policy import prompt
    from evaluate import episode
    if a.weights.resolve().name!=C["model_revision"] or torch.cuda.mem_get_info()[0]<9*1024**3:
        raise RuntimeError("pinned Qwen revision and 9 GiB free VRAM required")
    proc=AutoProcessor.from_pretrained(a.weights,local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(a.weights,local_files_only=True,device_map={"":0},
          dtype=torch.bfloat16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
          bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)).eval()
    ids=[proc.tokenizer.encode(v,add_special_tokens=False)[0] for v in "ABCD"]
    obs=read(a.output/"observations.json"); states=read(a.output/"states.json")
    cohort=[s for s in states if not s["task"].startswith("OOD") and s["trial"]<a.per_task]
    rows=[]; paired_orders=("full","no_recovery")
    class Lookup:
        def __init__(self,f): self.f=f
        def __getitem__(self,k): return self.f(k)
    with ExitStack() as stack, torch.inference_mode():
        workers={}
        for name,exe in [("geom",a.physics_python),("clip",a.clip_python)]:
            p=subprocess.Popen([exe,"-B",__file__,str(a.output),"--service",name,"--clip",str(a.clip)],
                               stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            def stop(worker=p):
                worker.stdin.close()
                try: worker.wait(timeout=8)
                except subprocess.TimeoutExpired: worker.terminate(); worker.wait()
            stack.callback(stop)
            if p.stdout.readline().strip()!="READY": raise RuntimeError(f"{name} worker failed")
            workers[name]=p
        def call(name,q):
            p=workers[name];p.stdin.write(json.dumps(q)+"\n");p.stdin.flush()
            return json.loads(p.stdout.readline())
        def run(s,mode,tag):
            calls=[]
            def planner(key):
                cards=call("clip",dict(key=key))
                q=prompt(obs[key],s,cards,True,True)
                with Image.open(a.output/"images"/(key+".png")) as im: img=im.convert("RGB")
                txt=proc.apply_chat_template([dict(role="user",content=[dict(type="image"),dict(type="text",text=q)])],
                                             tokenize=False,add_generation_prompt=True)
                inputs=proc(text=[txt],images=[img],return_tensors="pt",padding=True).to(model.device)
                scores=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float().cpu().tolist()
                calls.append(dict(key=key,choice=int(np.argmax(scores)),scores=scores))
                return {"both":{"scores":scores}}
            def measured(key):return Lookup(lambda skill:call("geom",dict(key=key,skill=skill,tag=tag)))
            t=time.perf_counter()
            r=episode(s,mode,obs,Lookup(measured),Lookup(planner))
            return dict(wall_s=time.perf_counter()-t,episode=r,model_calls=calls)
        run(cohort[0],"full","warmup")
        for i,s in enumerate(cohort):
            for mode in paired_orders[::1 if i%2==0 else -1]:
                rows.append(run(s,mode,f"{s['id']}:{mode}"))
            if i%20==0:print("timed pairs",i+1,len(cohort),flush=True)
    stats={}
    for mode in paired_orders:
        stats[mode]={}
        for cat in ["SG","IT","LH"]:
            sub=[r for r in rows if r["episode"]["mode"]==mode and r["episode"]["id"].startswith(cat)]
            stats[mode][cat]=dict(n=len(sub),success=sum(r["episode"]["success"] for r in sub),
                        mean_wall_s=statistics.mean(r["wall_s"] for r in sub))
    save(a.output/f"warm_online_{a.per_task}_per_task.json",dict(stats=stats,episodes=rows,
         scope="batch-1 from saved image files through fresh CPU CLIP, HAA, 8B NF4, fresh Panda geometry, analytic endpoint and receipts; no rendering, dynamics, model loading or FP8 KV",warmups=1))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);p.add_argument("--service",choices=["geom","clip"])
    p.add_argument("--weights",type=Path);p.add_argument("--clip",type=Path);p.add_argument("--per-task",type=int,choices=range(1,31),default=30)
    p.add_argument("--physics-python");p.add_argument("--clip-python")
    a=p.parse_args();serve(a) if a.service else work(a)
