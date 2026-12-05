"""Run a known set of prepared repetitions without replacing existing results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
from repetitions import SEEDS,path

def main(a):
    def work(i):
        d=path(i); deadline=time.monotonic()+1500
        need="evaluator_geometry.json" if a.stage=="clip" else "retrieval.json"
        while not (d/need).exists():
            if time.monotonic()>deadline: raise TimeoutError(f"{d}: no {need}")
            time.sleep(3)
        if a.stage=="vlm":
            import torch
            free,total=torch.cuda.mem_get_info()
            if free<9*1024**3: raise RuntimeError(f"Insufficient free VRAM: {free/1024**3:.2f} GiB")
        cmd=[sys.executable,"-B",str(Path(__file__).with_name("policy.py")),a.stage,str(d),str(a.weights),"--batch",str(a.batch)]
        env=dict(os.environ,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="3")
        if a.stage=="clip": env["CUDA_VISIBLE_DEVICES"]=""
        print("Start",d.name,a.stage,flush=True)
        log=d/(a.stage+"_run.log")
        with log.open("x") as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
        print("Done",d.name,a.stage,flush=True)
    with ThreadPoolExecutor(max_workers=2 if a.stage=="clip" else 1) as pool:
        list(pool.map(work,range(a.first-1,a.last)))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["clip","vlm"]);p.add_argument("weights",type=Path)
    p.add_argument("--first",type=int,default=1);p.add_argument("--last",type=int,default=len(SEEDS))
    p.add_argument("--batch",type=int,default=8)
    main(p.parse_args())
