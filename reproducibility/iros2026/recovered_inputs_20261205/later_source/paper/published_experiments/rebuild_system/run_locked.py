"""Run the frozen five cohorts sequentially on one GPU, verify each as it finishes."""
import argparse
from pathlib import Path
import subprocess
import sys
from common import HERE
from repetitions import path
from check_weights import verify

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("weights",type=Path)
    p.add_argument("--batch",type=int,default=12);p.add_argument("--first",type=int,choices=range(1,6),default=1)
    p.add_argument("--wait-weights",type=int,default=0)
    a=p.parse_args();verify(a.weights,a.wait_weights)
    def run(name,*args):
        subprocess.run([sys.executable,"-B",str(HERE/name),*map(str,args)],check=True)
    for i in range(a.first,6):
        run("batch.py","vlm",a.weights,"--first",i,"--last",i,"--batch",a.batch)
        run("evaluate.py",path(i-1));run("audit.py",path(i-1))
    run("repetitions.py","aggregate")
