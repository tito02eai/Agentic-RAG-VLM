"""New exogenous states and evaluator-only Panda IK / jaw and neighbor geometry."""
import argparse
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as b
import pybullet_data

from common import BANK, C, HERE, OBJECTS, OLD, P, read, save, sha
from collect import REST, components

Z = P["table_z_m"]
VIEW = b.computeViewMatrix((.72,-.62,Z+.62),(.50,0,Z+.055),(0,0,1))
PROJ = b.computeProjectionMatrixFOV(43,1,.02,2.)

def layout(task, trial, seed):
    ids = list(C["tasks"].get(task, ["puck" if task=="OOD_far" else "wood_cube"]))
    neighbor = C["neighbors"].get(task)
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-.023,.023,2)
    centers = [np.array([.51,0.])+shift] if len(ids)==1 else [
        np.array(x)+shift+rng.uniform(-.008,.008,2) for x in [[.44,-.15],[.53,0],[.48,.16]]]
    if neighbor:
        angle = -math.pi/2 + rng.uniform(-.65,.65) if task=="IT_ball_box" else rng.uniform(-math.pi,math.pi)
        dist = rng.uniform(.088,.121)
        centers.append(centers[0]+dist*np.array([math.cos(angle),math.sin(angle)]))
    rows = {}
    for obj, xy in zip(ids+([neighbor] if neighbor else []), centers):
        lo,hi=(.76,1.25) if task=="OOD_near" else (.94,1.06)
        scale=rng.uniform(lo,hi,3)
        yaw=rng.uniform(-math.pi/3,math.pi/3)
        if task=="OOD_id":
            scale=np.array(P["variants"]["bank_a"]["xyzh_scale"]); yaw=math.radians(-15)
        info=OBJECTS[obj]
        rows[obj]=dict(xy=xy.tolist(),yaw=yaw,dims=(np.array(info["xyz_cm"])*scale/100).tolist(),
                       mass=float(info["mass_kg"]*scale.prod()))
    return dict(task=task,trial=trial,seed=seed,objects=rows,targets=ids)

def add_body(obj,row):
    geom=components(OBJECTS[obj]["shape"], *row["dims"])
    shapes=dict(shapeTypes=[q["type"] for q in geom],radii=[q["radius"] for q in geom],
                halfExtents=[q["half"] for q in geom])
    pos=[q["pos"] for q in geom]; ori=[q["orn"] for q in geom]; lengths=[q["length"] for q in geom]
    col=b.createCollisionShapeArray(**shapes,lengths=lengths,collisionFramePositions=pos,collisionFrameOrientations=ori)
    vis=b.createVisualShapeArray(**shapes,lengths=lengths,visualFramePositions=pos,visualFrameOrientations=ori,
                                rgbaColors=[(*OBJECTS[obj]["rgb"],1)]*len(geom))
    return b.createMultiBody(0,col,vis,(*row["xy"],Z),b.getQuaternionFromEuler((0,0,row["yaw"])))

class World:
    def __init__(self,state):
        b.resetSimulation()
        b.setAdditionalSearchPath(pybullet_data.getDataPath())
        vis=b.createVisualShape(b.GEOM_BOX,halfExtents=[.3,.4,.02],rgbaColor=[.65,.62,.57,1])
        b.createMultiBody(0,-1,vis,(.51,0,Z-.02))
        self.arm=b.loadURDF("franka_panda/panda.urdf",(0,0,Z),useFixedBase=True)
        self.limits=[b.getJointInfo(self.arm,i)[8:10] for i in range(7)]
        self.reset_arm()
        self.state=state
        self.ids={k:add_body(k,v) for k,v in state["objects"].items()}
        self.probe=b.createMultiBody(0,b.createCollisionShape(b.GEOM_BOX,halfExtents=[.010,.052,.015]),
                                     -1,[0,0,-3])

    def reset_arm(self):
        for i,v in enumerate(REST):
            b.resetJointState(self.arm,i,v)

    def ik(self,point,orientation):
        self.reset_arm()
        for _ in range(5):
            q=b.calculateInverseKinematics(self.arm,11,point,orientation,maxNumIterations=100,residualThreshold=1e-5)[:7]
            for i,v in enumerate(q):
                b.resetJointState(self.arm,i,v)
        actual=b.getLinkState(self.arm,11,computeForwardKinematics=1)
        err=float(np.linalg.norm(np.array(actual[4])-point))
        rot_err=2*math.acos(min(1.,abs(np.dot(actual[5],orientation))))
        ok=all(lo<=v<=hi for v,(lo,hi) in zip(q,self.limits)) and err<.012 and rot_err<.10
        self.reset_arm()
        return dict(residual_m=err,rotation_error_rad=rot_err,joints=list(q),reachable=bool(ok))

    def image(self,target,out,key):
        _,_,rgba,_,seg=b.getCameraImage(256,256,VIEW,PROJ,renderer=b.ER_TINY_RENDERER)
        im=Image.fromarray(np.asarray(rgba,dtype=np.uint8).reshape(256,256,4)[:,:,:3])
        im.save(out/(key+".png"))
        y,x=np.where(np.asarray(seg).reshape(256,256)==self.ids[target])
        if len(x)<8:
            raise ValueError(f"Target not visible in {key}")
        box=[max(0,int(x.min())-4),max(0,int(y.min())-4),min(256,int(x.max())+5),min(256,int(y.max())+5)]
        im.crop(box).save(out/(key+"_crop.png"))
        return box

    def measure(self,target,skill,dest):
        row=self.state["objects"][target]; w,d,h=row["dims"]; yaw=row["yaw"]
        u=np.array([math.cos(yaw),math.sin(yaw),0.])
        pos=np.array([*row["xy"], Z+skill["z_height"]*h])+skill["offset_x_width"]*w*u
        angle=yaw+math.radians(skill["yaw_deg"])
        axis=np.array([-math.sin(angle),math.cos(angle),0.])
        hits=b.rayTestBatch([pos-.16*axis,pos+.16*axis],[pos+.16*axis,pos-.16*axis])
        contact=all(hit[0]==self.ids[target] for hit in hits)
        width=float(np.linalg.norm(np.subtract(hits[0][3],hits[1][3]))) if contact else None
        normal=min(abs(float(np.dot(hit[4],axis))) for hit in hits) if contact else 0.
        orn=b.getQuaternionFromEuler((math.pi,0,angle))
        ik=self.ik(pos,orn); up=self.ik(pos+[0,0,.12],orn)
        place=self.ik([*dest,Z+h*skill["z_height"]],orn) if dest else None
        others=[(name,self.state["objects"][name]) for name in self.ids if name!=target]
        direction=np.array([0.,-1.])
        if others:
            nearest=min(others,key=lambda x:np.linalg.norm(pos[:2]-x[1]["xy"]))[1]
            diff=pos[:2]-nearest["xy"]
            if np.linalg.norm(diff)>.001: direction=diff/np.linalg.norm(diff)
        clearance={}
        for label,v in [("front",[0,-1]),("away",direction)]:
            gap=.10
            for t in np.linspace(0,1,9):
                at=pos+np.r_[np.array(v)*(.075*t), .075*t]
                b.resetBasePositionAndOrientation(self.probe,at,b.getQuaternionFromEuler((0,0,angle)))
                for other,_ in others:
                    for c in b.getClosestPoints(self.probe,self.ids[other],.10):
                        gap=min(gap,c[8])
            clearance[label]=gap
        b.resetBasePositionAndOrientation(self.probe,[0,0,-3],[0,0,0,1])
        return dict(pick=ik,lift=up,place=place,width_m=width,contact_alignment=normal,
                    clearance_m=clearance,grasp=list(pos),bilateral_ray=contact)

def run(out):
    out.mkdir(parents=True); imgs=out/"images"; imgs.mkdir()
    save(out/"freeze.json",dict(protocol=C,hashes={p.name:sha(p) for p in [HERE/"protocol.json",
         HERE/"common.py",HERE/"scenes.py",HERE/"policy.py",HERE/"evaluate.py",OLD/"collect.py",
         BANK/"experience.json"]},pybullet=version("pybullet"),panda_urdf_sha256=sha(
             Path(pybullet_data.getDataPath())/"franka_panda/panda.urdf"),camera=[VIEW,PROJ]))
    states=[]; observations={}; measurements={}
    b.connect(b.DIRECT)
    try:
        for ti,task in enumerate([*C["tasks"],"OOD_id","OOD_near","OOD_far"]):
            for tr in range(C["trials_per_task"]):
                sid=f"{task}_{tr:02d}"
                state=layout(task,tr,C["base_seed"]+1000*ti+tr)
                world=World(state); state["id"]=sid; states.append(state)
                for i,obj in enumerate(state["targets"]):
                    key=f"{sid}_{i}"; box=world.image(obj,imgs,key)
                    remaining=list(world.ids)
                    dest=([.63,.18-i*.085] if task=="LH_clear" else
                          [.63,.16 if OBJECTS[obj]["fragility"]>0 else -.16]) if task.startswith("LH") else None
                    if task=="LH_sort" and i==2:
                        dest=[dest[0]-.075,dest[1]]
                    observations[key]=dict(target=obj,scene=sid,remaining=remaining,bbox=box,destination=dest,
                                           image_sha256=sha(imgs/(key+".png")),crop_sha256=sha(imgs/(key+"_crop.png")))
                    measurements[key]={s:world.measure(obj,P["skills"][s],dest) for s in C["skills"]}
                    b.removeBody(world.ids.pop(obj))
                if tr==0: print(task,flush=True)
    finally: b.disconnect()
    save(out/"states.json",states); save(out/"observations.json",observations); save(out/"evaluator_geometry.json",measurements)

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("output",type=Path); run(p.parse_args().output)
