"""Collect source experience and independent query labels using Panda contact dynamics."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pybullet as p
import pybullet_data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from agentic_rag_vlm.experience import atomic_json

DOMAIN = "new_panda_table_iv_proxy_retention"
REST = (0, -0.45, 0, -2.2, 0, 1.85, 0.8)
FINGERS = {9, 10}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def components(shape, w, d, h):
    """Return primitive proxy geometry in the object's base-origin frame."""
    identity = (0, 0, 0, 1)

    def part(kind, z, *, offset=0, radius=0, length=0, half=(0, 0, 0), orn=identity):
        return dict(type=kind, pos=(offset, 0, z), radius=radius, length=length, half=half, orn=orn)

    box, cyl = p.GEOM_BOX, p.GEOM_CYLINDER
    if shape == "box":
        return [part(box, h/2, half=(w/2, d/2, h/2))]
    if shape == "sphere":
        r = min(w, d, h)/2
        return [part(p.GEOM_SPHERE, r, radius=r)]
    if shape in ("capsule", "screwdriver"):
        r = min(d, h)/2
        side = p.getQuaternionFromEuler((0, math.pi/2, 0))
        if shape == "capsule":
            return [part(p.GEOM_CAPSULE, r, radius=r, length=w-2*r, orn=side)]
        return [part(cyl, r, radius=r, length=0.39*w, offset=0.19*w, orn=side),
                part(cyl, r, radius=r*0.3, length=0.61*w, offset=-0.305*w, orn=side)]
    r = min(w, d)/2
    if shape in ("cup", "bowl"):
        out = [part(cyl, 0.06*h, radius=r, length=0.12*h)]
        # Base, 12 wall segments and up to three handle parts fit the array limit.
        for k in range(12):
            a = 2*math.pi*k/12
            wall = part(box, 0.55*h, half=(0.022*r, r*math.tan(math.pi/12), 0.45*h),
                        orn=p.getQuaternionFromEuler((0, 0, a)))
            wall["pos"] = (0.977*r*math.cos(a), 0.977*r*math.sin(a), 0.55*h)
            out.append(wall)
        if shape == "cup":
            out.extend([part(box, h*z, offset=1.19*r, half=(0.25*r, 0.09*r, 0.045*h))
                        for z in (0.43, 0.74)])
            out.append(part(box, 0.585*h, offset=1.4*r, half=(0.075*r, 0.09*r, 0.20*h)))
        return out
    if shape == "bottle":
        return [part(cyl, 0.42*h, radius=r, length=0.84*h),
                part(cyl, 0.92*h, radius=r*0.48, length=0.16*h)]
    if shape == "stemware":
        return [part(cyl, 0.035*h, radius=r, length=0.07*h),
                part(cyl, 0.285*h, radius=r*0.16, length=0.50*h),
                part(cyl, 0.765*h, radius=r, length=0.47*h)]
    if shape == "cylinder":
        return [part(cyl, h/2, radius=r, length=h)]
    raise ValueError(f"Unsupported proxy shape: {shape}")


class Scene:
    def __init__(self, config, row, variant):
        self.config = config
        self.z = config["table_z_m"]
        self.hz = config["physics_hz"]
        self.open = config["full_aperture_m"]/2
        self.centre = np.array(variant["xy_m"])
        self.angle = math.radians(variant["yaw_deg"])
        self.dims = np.asarray(row["xyz_cm"])*np.asarray(variant["xyzh_scale"])/100
        p.resetSimulation()
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -config["gravity_m_s2"])
        p.setTimeStep(1/self.hz)
        p.setPhysicsEngineParameter(numSolverIterations=config["solver_iterations"],
                                    deterministicOverlappingPairs=1)
        half_table = [v/2 for v in config["table_xy_m"]] + [0.04]
        coll = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_table)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_table, rgbaColor=(0.55, 0.58, 0.60, 1))
        self.table = p.createMultiBody(0, coll, vis, (0.51, 0, self.z-0.04))
        self.arm = p.loadURDF("franka_panda/panda.urdf", (0, 0, self.z), useFixedBase=True)
        for joint, value in enumerate(REST):
            p.resetJointState(self.arm, joint, value)
        for joint in sorted(FINGERS):
            p.resetJointState(self.arm, joint, self.open)
            p.changeDynamics(self.arm, joint, lateralFriction=config["finger_friction"], frictionAnchor=1)
        geom = components(row["shape"], *self.dims)
        if len(geom) > 16:
            raise ValueError("Too many Bullet compound primitives")
        shapes = dict(shapeTypes=[q["type"] for q in geom], radii=[q["radius"] for q in geom],
                      halfExtents=[q["half"] for q in geom])
        coll = p.createCollisionShapeArray(**shapes, lengths=[q["length"] for q in geom],
                                           collisionFramePositions=[q["pos"] for q in geom],
                                           collisionFrameOrientations=[q["orn"] for q in geom])
        rgba = (*np.clip(np.asarray(row["rgb"])*variant["color_scale"], 0, 1), 1)
        vis = p.createVisualShapeArray(**shapes, lengths=[q["length"] for q in geom],
                                      rgbaColors=[rgba]*len(geom),
                                      visualFramePositions=[q["pos"] for q in geom],
                                      visualFrameOrientations=[q["orn"] for q in geom])
        if coll < 0 or vis < 0:
            raise RuntimeError("Proxy geometry failed to load")
        self.object = p.createMultiBody(row["mass_kg"], coll, vis, (*self.centre, self.z+0.005),
                                        p.getQuaternionFromEuler((0, 0, self.angle)),
                                        baseInertialFramePosition=(0, 0, self.dims[2]*0.4))
        p.changeDynamics(self.object, -1, lateralFriction=config["object_friction"],
                         rollingFriction=0.01, spinningFriction=0.001)
        self.fingers = self.open
        self.step = 0
        self.arm_q = REST
        self.tick(240)
        self.initial_body_position = self.body_position()

    def body_position(self):
        return np.array(p.getBasePositionAndOrientation(self.object)[0])

    def tcp(self):
        return np.array(p.getLinkState(self.arm, 11, computeForwardKinematics=True)[4])

    def dual_contact(self):
        return {x[3] for x in p.getContactPoints(self.arm, self.object) if x[9] > 0} >= FINGERS

    def tick(self, steps=1):
        p.setJointMotorControlArray(self.arm, list(range(7)), p.POSITION_CONTROL,
                                    targetPositions=self.arm_q, forces=[100]*7, positionGains=[0.15]*7)
        p.setJointMotorControlArray(self.arm, sorted(FINGERS), p.POSITION_CONTROL,
                                    targetPositions=[self.fingers]*2,
                                    forces=[self.config["force_limit_n_per_finger"]]*2)
        for _ in range(steps):
            p.stepSimulation()
            self.step += 1

    def render(self, path):
        size = 400
        view = p.computeViewMatrix((0.83, -0.43, self.z+0.44), (0.52, 0, self.z+0.075), (0, 0, 1))
        projection = p.computeProjectionMatrixFOV(37, 1, 0.02, 2.)
        _, _, rgb, _, mask = p.getCameraImage(size, size, viewMatrix=view, projectionMatrix=projection,
                                             renderer=p.ER_TINY_RENDERER, shadow=1)
        arr = np.asarray(rgb, dtype=np.uint8).reshape(size, size, 4)[..., :3].copy()
        labels = np.asarray(mask).reshape(size, size)
        v, u = np.where(labels == self.object)
        if len(u) < 20:
            raise RuntimeError("The fixed camera cannot provide a usable object crop")
        # A tight crop selects the configured target, bypassing grounding for both methods.
        box = (max(0, int(min(u))-10), max(0, int(min(v))-10),
               min(size, int(max(u))+11), min(size, int(max(v))+11))
        Image.fromarray(arr).crop(box).save(path)
        return dict(image=str(Path("images")/path.name), image_sha256=sha(path),
                    bbox=box, pixels=len(u), view_matrix=view, projection_matrix=projection)

    def move(self, xyz, orn, duration):
        start = self.tcp()
        n = int(duration * self.hz)
        limits = [p.getJointInfo(self.arm, i)[8:10] for i in range(7)]
        for j in range(1, n+1):
            frac = j/n
            point = start + (3*frac**2-2*frac**3)*(xyz-start)
            q = p.calculateInverseKinematics(self.arm, 11, point, orn,
                                             maxNumIterations=80, residualThreshold=1e-5)[:7]
            if any(a < lo-0.02 or a > hi+0.02 for a, (lo, hi) in zip(q, limits)):
                return dict(status="joint_limit", step=self.step, target_xyz_m=xyz.tolist(),
                            actual_xyz_m=self.tcp().tolist())
            self.arm_q = q
            self.tick()
        self.tick(24)
        actual = self.tcp()
        return dict(status="completed", step=self.step, target_xyz_m=xyz.tolist(),
                    actual_xyz_m=actual.tolist(), residual_m=float(np.linalg.norm(actual-xyz)))

    def try_skill(self, skill):
        rule = self.config["retention"]
        h = self.dims[2]
        offset = skill["offset_x_width"] * self.dims[0]
        xy = self.centre + offset*np.array([math.cos(self.angle), math.sin(self.angle)])
        grasp = np.r_[xy, self.z + max(0.003, skill["z_height"]*h)]
        lift = grasp + [0, 0, rule["lift_command_m"]]
        orn = p.getQuaternionFromEuler((math.pi, 0, self.angle+math.radians(skill["yaw_deg"])))
        out = dict(configured_grasp_xyz_m=grasp.tolist(), initial_body_xyz_m=self.initial_body_position.tolist(),
                   steps_at_start=self.step, phases={}, hold=[], physical_success=False)
        for name, target, duration in (("approach", lift, 1.6), ("descend", grasp, 1.25),
                                       ("close", grasp, 0.55), ("lift", lift, 1.2)):
            if name == "close":
                self.fingers = 0.
            receipt = self.move(target, orn, duration)
            out["phases"][name] = receipt
            if receipt["status"] != "completed" or receipt["residual_m"] > rule["max_pick_tcp_residual_m"]:
                return dict(out, reason=f"{name}_motion_rejected", steps_at_end=self.step)
        run = best = 0
        for _ in range(rule["hold_steps"]):
            self.tick()
            dz = float(self.body_position()[2]-self.initial_body_position[2])
            dual = self.dual_contact()
            out["hold"].append([self.step, dz, dual])
            run = run+1 if dual and dz >= rule["minimum_final_object_rise_m"] else 0
            best = max(best, run)
        held = best >= rule["minimum_consecutive_bilateral_hold_steps"] and run > 0
        return dict(out, physical_success=held, reason="retained" if held else "not_retained",
                    max_consecutive_bilateral_hold=best, final_rise_m=out["hold"][-1][1],
                    steps_at_end=self.step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    d = args.output
    d.mkdir(parents=True)
    (d/"images").mkdir()
    config_file = HERE/"protocol.json"
    config = json.loads(config_file.read_text())
    urdf = Path(pybullet_data.getDataPath())/"franka_panda/panda.urdf"
    freeze = dict(protocol=config, protocol_sha256=sha(config_file),
                  source_sha256={name: sha(HERE/name) for name in ("collect.py", "rank.py")},
                  pybullet_version=version("pybullet"), numpy_version=version("numpy"),
                  panda_urdf_sha256=sha(urdf), gpu_used=False,
                  evidence_kind="new_contact_simulation_not_original_trials")
    atomic_json(d/"frozen_protocol.json", freeze)
    p.connect(p.DIRECT)
    samples, trials = {}, {}
    try:
        for spec in config["objects"]:
            for name, variant in config["variants"].items():
                sample_id = spec["id"]+"/"+name
                scene = Scene(config, spec, variant)
                img = d/"images"/(sample_id.replace("/", "__")+".png")
                samples[sample_id] = dict(spec=spec["id"], split=name, **scene.render(img))
                good = 0
                for label, skill in config["skills"].items():
                    scene = Scene(config, spec, variant)
                    trial = scene.try_skill(skill)
                    good += trial["physical_success"]
                    trials[sample_id+"/"+label] = dict(sample_id=sample_id, skill=label, **trial)
                print(f"{sample_id}: {good}/{len(config['skills'])} retained", flush=True)
            atomic_json(d/"samples.json", samples)
            atomic_json(d/"trials.json", trials)
    finally:
        p.disconnect()
    relevance = {sample: [skill for skill in config["skills"]
                          if trials[sample+"/"+skill]["physical_success"]]
                 for sample, details in samples.items() if details["split"] == "query"}
    atomic_json(d/"label_lock.json", dict(
        frozen_protocol_sha256=sha(d/"frozen_protocol.json"),
        samples_sha256=sha(d/"samples.json"), trials_sha256=sha(d/"trials.json"),
        whole_exhaustive_grid=True, label_scope="Panda successful lift/hold; no place or fracture model",
        acquired_before_any_retrieval_ranking=True, relevant_skills=relevance))
    print(f"Saved {len(trials)} physical trials and {len(relevance)} frozen query labels.", flush=True)


if __name__ == "__main__":
    main()
