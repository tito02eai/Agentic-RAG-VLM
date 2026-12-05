"""Verify the four official LFS objects against their published SHA256 before inference."""
import argparse
import hashlib
from pathlib import Path
import time
from common import C,read

PARTS=[
    (4902275944,"d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa"),
    (4915962496,"8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5"),
    (4999831048,"83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192"),
    (2716270024,"0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5")]

def verify(weights,wait):
    assert weights.resolve().name==C["model_revision"]
    index=read(weights/"model.safetensors.index.json")["weight_map"]; paths=[]
    for i,(size,h) in enumerate(PARTS,1):
        p=weights/f"model-{i:05}-of-00004.safetensors"; assert p.name in index.values()
        paths.append((p,size,h))
    deadline=time.monotonic()+wait
    while not all(p.exists() and p.stat().st_size==n for p,n,_ in paths):
        if time.monotonic()>=deadline: raise TimeoutError("official checkpoint not complete")
        time.sleep(5)
    for p,_,h in paths:
        with p.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==h,p
        print("verified",p.name,h,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("weights",type=Path);p.add_argument("--wait",type=int,default=0)
    a=p.parse_args();verify(a.weights,a.wait)
