"""Out-of-cohort controls; no paper rates or model scores are consulted."""
import argparse
from pathlib import Path
import pybullet as b
from common import C, OBJECTS, P, save
from evaluate import assess,episode
from scenes import World,layout

def main(path):
    b.connect(b.DIRECT)
    try:
        state=layout("SG_cube",0,991); world=World(state)
        def measure(x):
            m=world.measure("wood_cube",dict(P["skills"]["center_y"],offset_x_width=x),None)
            return assess(m,OBJECTS["wood_cube"],state["objects"]["wood_cube"],15,.08,"front",None)
        good,empty=measure(0.),measure(2.0)
        assert good["success"] and not empty["success"] and not empty["checks"]["opposing_surfaces"]
        s=layout("IT_cup_vase",0,992)
        x,y=s["objects"]["ceramic_cup"]["xy"]
        s["objects"]["glass_vase"]["xy"]=[x,y-.078]
        s["objects"]["ceramic_cup"]["yaw"]=0.
        w=World(s); m=w.measure("ceramic_cup",P["skills"]["center_y"],None)
        gaps=m["clearance_m"]
        assert gaps["front"]<gaps["away"]
        lh=layout("LH_clear",0,993); lh["id"]="dev"
        m={"pick":{"reachable":True,"residual_m":0},"lift":{"reachable":True},"place":{"reachable":True},
           "width_m":.04,"bilateral_ray":True,"contact_alignment":1., "clearance_m":{"front":.1,"away":.1}}
        geom={}; observations={}; outputs={}
        for i,obj in enumerate(lh["targets"]):
            key=f"dev_{i}"; observations[key]=dict(target=obj,remaining=[obj],destination=[.6,0])
            geom[key]={k:dict(m,place={"reachable":i!=2}) for k in C["skills"]}
            outputs[key]={"bare":{"scores":[3,2,1,0]}}
        partial=episode(lh,"vlm_only",observations,geom,outputs)
        assert partial["completed"]==lh["targets"][:2] and not partial["success"]
        save(path,dict(kind="out_of_cohort_controls_not_experimental_rows",held_geometry=good,
                       missed_geometry=empty,neighbor_gap_m=gaps,
                       partial_long_sequence=partial))
    finally:b.disconnect()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);main(p.parse_args().output)
