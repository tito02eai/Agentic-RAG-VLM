"""V-A deployment benchmark entry; blocked rather than substituting 4090 or non-FP8 cache."""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import subprocess
import time
from common import C,read,save,sha
from check_weights import verify

def main(a):
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free",
              "--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(gpu)!=1 or "RTX 5090" not in gpu[0] or int(gpu[0].split(",")[2])<28*1024:
        raise SystemExit(f"Not run: requires one available RTX 5090 with >=28 GiB free. Found {gpu}")
    if a.out.exists(): raise FileExistsError(a.out)
    verify(a.weights,0)
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    quant=a.arm=="bnb4_fp8kv"
    engine=LLM(model=str(a.weights),tensor_parallel_size=1,dtype="float16",
               quantization="bitsandbytes" if quant else None,
               load_format="bitsandbytes" if quant else "auto",
               kv_cache_dtype="fp8_e4m3" if quant else "auto",enable_prefix_caching=False,
               max_model_len=2048,gpu_memory_utilization=.88,limit_mm_per_prompt={"image":1},seed=20261130)
    config=engine.llm_engine.vllm_config
    if config.model_config.quantization!=("bitsandbytes" if quant else None) or str(config.cache_config.cache_dtype)!=("fp8_e4m3" if quant else "auto"):
        raise RuntimeError("Engine did not select the requested precision")
    if config.model_config.dtype!=torch.float16: raise RuntimeError("FP16 compute expected")
    proc=AutoProcessor.from_pretrained(a.weights,local_files_only=True)
    params=SamplingParams(temperature=0,max_tokens=64,min_tokens=64,ignore_eos=True)
    instruction="Describe the visible objects and suggest a suitable robot grasp strategy."
    prompt=proc.apply_chat_template([dict(role="user",content=[dict(type="image"),dict(type="text",text=instruction)])],
                                   tokenize=False,add_generation_prompt=True)
    files=[a.cohort/"images"/f"{task}_00_0.png" for task in C["tasks"]]
    samples=[]
    for f in [files[0]]+files:
        with Image.open(f) as im: img=im.convert("RGB")
        request=dict(prompt=prompt,multi_modal_data={"image":img})
        t=time.perf_counter(); response=engine.generate([request],params,use_tqdm=False)[0].outputs[0]
        wall=time.perf_counter()-t; tokens=list(response.token_ids)
        if len(tokens)!=64: raise RuntimeError("Invalid response length")
        samples.append(dict(image=f.name,image_sha256=sha(f),out_tokens=tokens,wall_s=wall))
    measured=samples[1:]
    save(a.out,dict(scope="new fixed-length batch-one multimodal requests; not historical token traces",
         gpu=gpu[0],arm=a.arm,revision=C["model_revision"],vllm=version("vllm"),torch=version("torch"),
         prompt=instruction,precision=str(config.model_config.dtype),quantization=config.model_config.quantization,
         kv_dtype=str(config.cache_config.cache_dtype),warmup=samples[0],rows=measured,
         effective_generated_tokens_per_s=sum(len(r["out_tokens"]) for r in measured)/sum(r["wall_s"] for r in measured)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=["fp16","bnb4_fp8kv"])
    p.add_argument("weights",type=Path);p.add_argument("cohort",type=Path);p.add_argument("out",type=Path)
    main(p.parse_args())
