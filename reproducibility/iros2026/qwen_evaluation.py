"""New Qwen RGB-D action evaluation using the archived analytical scorer.

This adapter evaluates one grasp from a declared SG/IT scene snapshot. Its
outputs are new reconstruction records, with input and scorer fingerprints.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
SCORER = ROOT / "historical_source/4f88288/run_full_experiments.py"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_array(value, shape, label):
    source = np.asarray(value)
    if source.dtype.kind not in "uif":
        raise ValueError(f"{label} must contain numeric values.")
    array = source.astype(float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite array of shape {shape}.")
    return array


@lru_cache(maxsize=1)
def archived_scorer():
    """Import definitions without invoking the historical experiment entry point."""
    name = "_iros2026_archived_analytical_scorer"
    spec = importlib.util.spec_from_file_location(name, SCORER)
    if spec is None or spec.loader is None:
        raise ValueError("The archived analytical scorer could not be loaded.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class EvaluationInput:
    depth_path: Path
    depth_descriptor: dict
    depth_m: np.ndarray
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    evaluator: dict

    def provenance(self):
        return {
            "metric_depth": self.depth_descriptor,
            "metric_depth_sha256": file_hash(self.depth_path),
            "metric_depth_shape": list(self.depth_m.shape),
            "camera_axes": "OpenCV camera: x right, y down, z forward; depth is camera-z",
            "intrinsics": self.intrinsics.tolist(),
            "camera_to_world": self.camera_to_world.tolist(),
            "evaluator_scene": self.evaluator,
            "scorer_path": SCORER.relative_to(ROOT).as_posix(),
            "scorer_sha256": file_hash(SCORER),
            "evaluation_adapter_sha256": file_hash(Path(__file__)),
            "pixel_sampling": "nearest pixel, floor(value + 0.5), clamped at final image edge",
        }


def prepare_evaluation(row, base, image_size, task):
    """Validate an evaluation input without calling a model or executing a grasp."""
    if task["group"] not in ("SG", "IT"):
        raise ValueError(
            "Snapshot evaluation supports SG/IT single grasps only. "
            "LH tasks require fresh observations after each action."
        )
    descriptor = row["metric_depth"]
    path = (base / descriptor["path"]).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Metric depth must be a file inside the manifest directory.")
    scale = descriptor["scale_to_m"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Metric depth needs a positive finite scale_to_m.")
    if path.suffix.lower() == ".npy":
        depth = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            depth = np.asarray(image)
        if depth.dtype != np.uint16:
            raise ValueError("Image metric depth must be a 16-bit single-channel image.")
    expected_shape = (image_size[1], image_size[0])
    if depth.dtype.kind not in "uif" or depth.shape != expected_shape:
        raise ValueError("Metric depth must be numeric H x W, matching RGB and depth visualization.")
    depth_m = depth.astype(float) * scale
    if not np.isfinite(depth_m).all() or np.any(depth_m < 0):
        raise ValueError("Metric depth must be finite and nonnegative; zero denotes a missing sample.")
    camera = row["camera"]
    intrinsics = finite_array(camera["intrinsics"], (3, 3), "intrinsics")
    if (
        intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
        or not np.allclose(intrinsics[2], [0, 0, 1])
        or abs(np.linalg.det(intrinsics)) < 1e-12
    ):
        raise ValueError("Provide calibrated pinhole intrinsics with positive focal lengths.")
    transform = finite_array(camera["camera_to_world"], (4, 4), "camera_to_world")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
    ):
        raise ValueError("camera_to_world must be a proper rigid transform in metres.")
    evaluator = row["evaluator"]
    if type(evaluator["seed"]) is not int or not 0 <= evaluator["seed"] <= 2**32 - 1:
        raise ValueError("Provide an explicit uint32 evaluator seed.")
    objects = evaluator["objects"]
    target_id = evaluator["target_id"]
    if not isinstance(objects, list) or not objects:
        raise ValueError("The evaluator needs its initial object scene.")
    if type(target_id) is not int or not 0 <= target_id < len(objects):
        raise ValueError("target_id must index the evaluator object list.")
    module = archived_scorer()
    allowed_fields = {field.name for field in fields(module.SimObject)} - {"obj_id"}
    names = set()
    for obj in objects:
        if set(obj) - allowed_fields:
            raise ValueError("Unknown fields in the evaluator object scene.")
        if not all(isinstance(obj.get(key), str) and obj[key].strip() for key in ("name", "category")):
            raise ValueError("Each evaluator object needs a name and category.")
        if obj["name"] in names:
            raise ValueError("Evaluator object names must be unique.")
        names.add(obj["name"])
        finite_array(obj["position"], (3,), "object position")
        if np.any(finite_array(obj["size"], (3,), "object size half-extents") <= 0):
            raise ValueError("Object size half-extents must be positive.")
        for key in ("mass", "friction", "fragility", "grasp_difficulty"):
            if key in obj:
                value = obj[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Object {key} must be finite and nonnegative.")
                if key in ("fragility", "grasp_difficulty") and value > 1:
                    raise ValueError(f"Object {key} must be within [0, 1].")
        for key in ("is_fragile", "is_deformable", "is_transparent"):
            if key in obj and type(obj[key]) is not bool:
                raise ValueError(f"Object {key} must be a boolean.")
    aliases = evaluator.get("target_aliases", [])
    if not isinstance(aliases, list) or not all(isinstance(item, str) and item.strip() for item in aliases):
        raise ValueError("target_aliases must be a list of explicit target names.")
    return EvaluationInput(path, {"path": path.relative_to(base).as_posix(), "scale_to_m": scale},
                           depth_m, intrinsics, transform, evaluator)


def action_from_reply(reply, inputs):
    """Ground the model's pixel using measured depth, without a truth-position fallback."""
    if not isinstance(reply, dict):
        raise ValueError("The model reply must contain an action JSON object.")
    if not isinstance(reply.get("target"), str) or not reply["target"].strip():
        raise ValueError("The model must identify its target.")
    pixel = finite_array(reply["contact_pixel_xy"], (2,), "contact_pixel_xy")
    width, height = inputs.depth_m.shape[1], inputs.depth_m.shape[0]
    if np.any(pixel < 0) or pixel[0] >= width or pixel[1] >= height:
        raise ValueError("Model contact pixel is outside the original RGB image.")
    # Select the nearest pixel explicitly; do not reinterpret normalized coordinates.
    x = min(int(np.floor(pixel[0] + .5)), width - 1)
    y = min(int(np.floor(pixel[1] + .5)), height - 1)
    depth_m = inputs.depth_m[y, x]
    if depth_m <= 0:
        raise ValueError("The selected contact pixel has no valid metric depth.")
    camera_point = np.linalg.solve(inputs.intrinsics, [pixel[0], pixel[1], 1.0]) * depth_m
    world_point = finite_array(
        (inputs.camera_to_world @ np.append(camera_point, 1))[:3],
        (3,), "calibrated world contact",
    )
    direction = finite_array(reply["approach_direction"], (3,), "approach_direction")
    if not np.isclose(np.linalg.norm(direction), 1, atol=1e-3):
        raise ValueError("approach_direction must be a world-frame unit vector.")
    for key in ("gripper_width_m", "force_n"):
        if type(reply[key]) not in (int, float) or not math.isfinite(reply[key]) or reply[key] <= 0:
            raise ValueError(f"Model {key} must be positive and finite.")
    if not .005 <= reply["gripper_width_m"] <= .08:
        raise ValueError("Model aperture is outside the archived Panda gripper range [0.005, 0.08] m.")
    if reply["grasp_type"] not in ("power", "pinch", "side"):
        raise ValueError("Model grasp_type must be power, pinch, or side.")
    action = archived_scorer().GraspAction(
        target_position=world_point,
        approach_direction=direction,
        gripper_width=float(reply["gripper_width_m"]),
        force=float(reply["force_n"]),
        grasp_type=reply["grasp_type"],
    )
    return action, {
        "contact_pixel_xy": pixel.tolist(),
        "sampled_depth_pixel_xy": [x, y],
        "depth_m": float(depth_m),
        "target_position_world_m": world_point.tolist(),
        "approach_direction_world": direction.tolist(),
        "gripper_width_m": action.gripper_width,
        "force_n": action.force,
        "grasp_type": action.grasp_type,
    }


def evaluate_reply(result, inputs):
    """Evaluate a genuine reply once, using the archived scorer's outcome rules."""
    if not isinstance(result.response_model, str) or "qwen3-vl-8b" not in result.response_model.lower():
        raise ValueError("A response identifying Qwen3-VL-8B is required before evaluation.")
    action, grounded = action_from_reply(result.parsed, inputs)
    evaluator = inputs.evaluator
    expected = evaluator["objects"][evaluator["target_id"]]["name"]
    aliases = {name.casefold().strip() for name in [expected, *evaluator.get("target_aliases", [])]}
    if result.parsed["target"].casefold().strip() not in aliases:
        return {
            "status": "target_mismatch", "success": False, "outcome": "wrong_target",
            "action": grounded, "execution_ms": 0.0,
        }
    module = archived_scorer()
    simulator = module.FrankaSimulator(seed=evaluator["seed"])
    for obj in evaluator["objects"]:
        simulator.add_object(**obj)
    start = time.perf_counter()
    outcome, details = simulator.execute_grasp(action, evaluator["target_id"])
    return {
        "status": "evaluated", "success": outcome is module.GraspOutcome.SUCCESS,
        "outcome": outcome.value, "action": grounded, "factors": details,
        "execution_ms": (time.perf_counter() - start) * 1000,
    }
