"""Policy-side inputs only; never load evaluator geometry or query-side grasp outcomes."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import version
import time
import numpy as np
from common import BANK, C, OBJECTS, read, save, sha

def retrieve(d,model):
    import torch
    from agentic_rag_vlm.visual import CLIPVisualEncoder
    from agentic_rag_vlm.experience import ExperienceStore
    from agentic_rag_vlm.retrieval import HAARetriever, NoCompatibleExperience
    torch.set_num_threads(4)
    enc=CLIPVisualEncoder(model,device="cpu")
    store=ExperienceStore.load(BANK/"experience.json")
    if store.embedding_space!=enc.embedding_space: raise ValueError("wrong encoder")
    r=HAARetriever(store)
    obs=read(d/"observations.json"); keys=list(obs); records={}
    for j in range(0,len(keys),8):
        batch=keys[j:j+8]
        for k,vec in zip(batch,enc.encode([d/"images"/(key+"_crop.png") for key in batch]),strict=True):
            obj=obs[k]["target"]; s=OBJECTS[obj]
            target=SimpleNamespace(name=obj,affordance_type=s["type"],**{f:s[f] for f in
                                      ["category","superclass","material","fragility","region"]})
            try: cards=r.retrieve(target,vec,embedding_space=enc.embedding_space).ranked_cards
            except NoCompatibleExperience: cards=[]
            records[k]=[dict(id=c["card_id"],skill=c["strategy"]["id"],outcome=c["outcome"],
                             score=c["final_score"]) for c in cards]
    save(d/"retrieval.json",dict(bank_sha256=sha(BANK/"experience.json"),embedding=enc.embedding_space,rows=records))

def relation(obs,scene):
    obj=obs["target"]; xy=np.asarray(scene["objects"][obj]["xy"])
    others=[(n,float(np.linalg.norm(xy-scene["objects"][n]["xy"]))) for n in obs["remaining"] if n!=obj]
    return [(n,round(dist,4)) for n,dist in others if dist<=.15]

def prompt(o,s,cards,graph,rag):
    target=o["target"]; box=o["bbox"]
    q=(f"Choose a parallel-jaw grasp for the {target.replace('_',' ')} in the image. "
       f"Target box (pixels in 256x256): {box}. Four allowed choices in the object's local axes: "
       "A: centered, close across X; B: centered, close across Y; "
       "C: toward the positive X edge at 46% of object width, close across X; "
       "D: at 62% of width toward positive X (e.g. a projecting handle), close across Y. ")
    if rag:
        desc=", ".join(f"{C['skills'].index(c['skill'])+1}:{c['skill']}, previous lift {'held' if c['outcome'] else 'failed'}" for c in cards)
        q+="Relevant past grasp records, in ranked order: "+(desc or "none")+". "
    if graph:
        near=relation(o,s)
        q+="Scene relations: "+(", ".join(f"{n} is {dist:.3f}m from target" for n,dist in near) or "no object within 0.15m")+". "
    return q+"Answer only A, B, C or D."

def vlm(d,weights,batch_size):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    if weights.resolve().name!=C["model_revision"]: raise ValueError("pass the pinned HF snapshot")
    processor=AutoProcessor.from_pretrained(weights,local_files_only=True)
    processor.tokenizer.padding_side="left"
    model=Qwen3VLForConditionalGeneration.from_pretrained(weights,local_files_only=True,device_map={"":0},
        dtype=torch.bfloat16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
          bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)).eval()
    ids=[processor.tokenizer.encode(x,add_special_tokens=False) for x in "ABCD"]
    assert all(len(v)==1 for v in ids)
    tok=[v[0] for v in ids]
    obs=read(d/"observations.json"); states={s["id"]:s for s in read(d/"states.json")}
    cards=read(d/"retrieval.json")["rows"]; jobs=[]
    for key,o in obs.items():
        for g,r,label in [(0,0,"bare"),(1,0,"graph"),(0,1,"rag"),(1,1,"both")]:
            q=prompt(o,states[o["scene"]],cards[key],g,r)
            jobs.append((key,label,q))
    rows={}; started=time.perf_counter()
    with torch.inference_mode():
        for j in range(0,len(jobs),batch_size):
            batch=jobs[j:j+batch_size]; imgs=[]; texts=[]
            for k,_,q in batch:
                with Image.open(d/"images"/(k+".png")) as image: imgs.append(image.convert("RGB"))
                texts.append(processor.apply_chat_template([dict(role="user",content=[
                    dict(type="image"),dict(type="text",text=q)])],tokenize=False,add_generation_prompt=True))
            inputs=processor(text=texts,images=imgs,return_tensors="pt",padding=True).to(model.device)
            t=time.perf_counter()
            pred=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,:]
            selected=pred[:,tok].float().cpu().tolist(); greedy=pred.argmax(dim=-1).cpu().tolist()
            dt=time.perf_counter()-t
            for (k,label,q),logits,token in zip(batch,selected,greedy,strict=True):
                rows.setdefault(k,{})[label]=dict(prompt=q,image_sha256=obs[k]["image_sha256"],
                    scores=logits,unrestricted_top_token=token,choice=int(np.argmax(logits)),batch_offset=j)
            if j==0 or j%(batch_size*40)==0: print(f"VLM {j+len(batch)}/{len(jobs)}, batch {dt:.3f}s",flush=True)
    save(d/"vlm.json",dict(model=C["model_id"],revision=C["model_revision"],weights={
        f.name:f.resolve().name for f in sorted(weights.glob("*.safetensors"))},
        versions={k:version(k) for k in ["torch","transformers","bitsandbytes"]},
        gpu=torch.cuda.get_device_name(),precision="bnb NF4, double quant, bf16 compute, default KV not FP8",
        letter_tokens=tok,batch_size=batch_size,wall_s=time.perf_counter()-started,rows=rows))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["clip","vlm"])
    p.add_argument("output",type=Path); p.add_argument("weights",type=Path); p.add_argument("--batch",type=int,default=4)
    a=p.parse_args()
    if a.stage=="clip": retrieve(a.output,a.weights)
    else: vlm(a.output,a.weights,a.batch)
