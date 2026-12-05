"""New, observation-bound implementations of the seven manuscript profiles.

This module does not recreate historical observations or report new results.
CLIP/source provenance must be verified when importing the supplied store; a
matching encoder identifier is necessary but cannot prove how a vector arose.
"""
from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from agentic_rag_vlm.experience import ExperienceStore
from agentic_rag_vlm.pipeline import AgenticPipeline, GraspAction, PipelineConfig
from agentic_rag_vlm.reasoning import VLMReasoner
from agentic_rag_vlm.retrieval import HAARetriever


PROFILES = ("Full", "w/o Recovery", "w/o Episodic Memory", "w/o Scene Graph",
            "Heuristic", "w/o HAA-RAG", "VLM-Only")
DIRECTION_ATOL = 1e-6


def normalize_profile(profile):
    """Canonical manuscript names, with explicit spelling aliases only."""
    if not isinstance(profile, str):
        raise ValueError("profile must be a string")
    key = re.sub(r"[\s_-]+", "", profile).casefold()
    aliases = {re.sub(r"[\s_-]+", "", name).casefold(): name for name in PROFILES}
    aliases.update({"w/oreflection": "w/o Recovery", "w/omemory": "w/o Episodic Memory"})
    aliases.update({"norecovery": "w/o Recovery", "nomemory": "w/o Episodic Memory",
                    "noscenegraph": "w/o Scene Graph", "norag": "w/o HAA-RAG"})
    if key not in aliases:
        raise ValueError(f"unsupported profile: {profile}; choose one of {PROFILES}")
    return aliases[key]


class AuditedQwenClient:
    """Record exact calls without adding timers or replacing a model reply."""
    def __init__(self, client):
        if client is None or not callable(getattr(client, "infer", None)):
            raise ValueError("a Qwen infer(images, prompt) client is required")
        self.inner = client
        self.calls = []

    def infer(self, images, prompt):
        images = [Path(path) for path in images]
        receipt = {"prompt": prompt, "images": [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in images]}
        self.calls.append(receipt)
        try:
            result = self.inner.infer(images, prompt)
            record = result.to_dict()
            try:
                json.dumps(record, allow_nan=False)
            except (TypeError, ValueError):
                # A malformed parsed action must not make the final audit log
                # unwritable. Keep the exact raw response text and any safe
                # metadata, but never allow the malformed action to execute.
                safe = {}
                for key, value in record.items():
                    if not isinstance(key, str) or key in {"parsed", "usage", "parse_error"}:
                        continue
                    try:
                        json.dumps(value, allow_nan=False)
                    except (TypeError, ValueError):
                        safe[key] = None
                    else:
                        safe[key] = deepcopy(value)
                safe.update(parsed=None, usage={}, parse_error=(
                    "Response metadata or parsed JSON contains non-finite or unsupported values."))
                receipt.update(safe)
                raise ValueError(safe["parse_error"])
            receipt.update(deepcopy(record))
            if not isinstance(result.response_model, str) or "qwen3-vl-8b" not in result.response_model.casefold():
                raise ValueError("response_model must identify Qwen3-VL-8B")
            return result
        except Exception as exc:
            receipt["error"] = f"{type(exc).__name__}: {exc}"
            raise


class TaskAwareReasoner(VLMReasoner):
    def __init__(self, client, pipeline):
        super().__init__(client)
        self.pipeline = pipeline

    def _call(self, stage, payload, expected, *, images=None):
        payload = {**payload, "task_instruction": self.pipeline.task_instruction,
                   "task_requirements": deepcopy(self.pipeline.paper_requirements)}
        return super()._call(stage, payload, expected, images=images)


def _bound_target(pipeline, target, objects):
    bound = pipeline.bound_observation
    if bound is None:
        raise ValueError("bind an actual public observation before planning")
    if dict(objects) != bound.objects or target.name not in bound.objects or bound.objects[target.name] != target:
        raise ValueError("planning objects must be those of the currently bound observation")


def _direction(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1., atol=DIRECTION_ATOL, rtol=0):
        raise ValueError("observed approach direction must be a finite world-frame unit vector")
    return vector.tolist()


class ObservationBoundPipeline(AgenticPipeline):
    """Keep existing HAA, constraints, memory and recovery implementations."""
    def plan(self, target, objects, *, use_memory=True):
        _bound_target(self, target, objects)
        action, evidence = super().plan(target, objects, use_memory=use_memory)
        evidence["task_instruction"] = self.task_instruction
        evidence["task_requirements"] = deepcopy(self.paper_requirements)
        evidence["observation_id"] = self.bound_observation.observation_id
        if self.paper_requirements.get("required_approach") in ("side", "lateral"):
            direction = self.scene_context.get("grasp_approach_directions", {}).get(target.name)
            if direction is None:
                raise ValueError("side-approach task needs an observed grasp_approach_directions entry")
            source = self.scene_context.get("grasp_approach_direction_sources", {}).get(target.name)
            if not isinstance(source, str) or not source.strip():
                raise ValueError("side-approach direction needs an explicit observed source")
            vector = _direction(direction)
            if abs(vector[2]) > DIRECTION_ATOL:
                raise ValueError("side-approach direction must be horizontal within 1e-6")
            action = replace(action, strategy={**action.strategy, "approach": "lateral",
                             "approach_direction_world": vector})
            evidence["implementation_choices"] = [{
                "choice": "task-required lateral grasp from caller-supplied observed geometry",
                "direction_source": source,
                "direction_source_field": "scene_context.grasp_approach_direction_sources",
                "horizontal_z_tolerance": DIRECTION_ATOL,
                "historical_reconstruction": False}]
        return action, evidence


class QwenOnlyPipeline(AgenticPipeline):
    """Direct pixel-action prediction, with measured RGB-D grounding only."""
    def plan(self, target, objects, *, use_memory=True):
        _bound_target(self, target, objects)
        if self.grounding is None:
            raise ValueError("VLM-Only requires metric depth, intrinsics and camera_to_world")
        payload = {"task_instruction": self.task_instruction,
                   "requested_target_id": target.name,
                   "task_requirements": deepcopy(self.paper_requirements),
                   "image_width": int(self.grounding.depth_m.shape[1]),
                   "image_height": int(self.grounding.depth_m.shape[0]),
                   "camera_to_world": self.grounding.camera_to_world.tolist()}
        prompt = (
            "Plan a single robot grasp using the supplied current observation images and task. "
            "The first image uses the original RGB pixel coordinates. Identify the requested target; "
            "do not substitute another object. Return only JSON with target (the supplied target ID), "
            "contact_pixel_xy (original-image pixel x,y), approach_direction (world-frame unit vector "
            "pointing along approach motion), gripper_width_m (0.005 to 0.08), force_n (positive), "
            "grasp_type (power, pinch, or side). Top-down approach is world [0,0,-1]; a required "
            "side approach must be horizontal and justified by the images. Do not return metric "
            "target coordinates; contact position will be measured from calibrated depth.\n"
            + json.dumps(payload, ensure_ascii=False, allow_nan=False))
        result = self.audit_client.infer(self.bound_observation.images, prompt)
        if not isinstance(result.parsed, dict):
            raise ValueError("VLM-Only reply must be parsed action JSON")
        if result.parsed.get("target") != target.name:
            raise ValueError("VLM-Only reply target does not match the requested observed identity")
        # Import definitions only; this adapter does not invoke the archived experiment runner.
        from reproducibility.iros2026.qwen_evaluation import action_from_reply
        _, grounded = action_from_reply(result.parsed, self.grounding)
        vector = _direction(grounded["approach_direction_world"])
        side = self.paper_requirements.get("required_approach") in ("side", "lateral")
        if side and abs(vector[2]) > DIRECTION_ATOL:
            raise ValueError("model failed the task's required horizontal side approach")
        approach = ("top" if np.allclose(vector, [0, 0, -1], atol=DIRECTION_ATOL, rtol=0)
                    else "lateral" if abs(vector[2]) <= DIRECTION_ATOL else "custom")
        strategy = {"synergy": grounded["grasp_type"], "force_n": grounded["force_n"],
                    "aperture_m": grounded["gripper_width_m"],
                    "approach": approach,
                    "approach_direction_world": vector}
        action = GraspAction(target.name, tuple(grounded["target_position_world_m"]), strategy,
                             {"active": False, "blocked": False, "reason": "VLM-Only: no scene graph"},
                             "qwen3_vl_only")
        return action, {"profile": self.profile, "observation_id": self.bound_observation.observation_id,
                        "grounding": grounded, "model_call_index": len(self.model_calls)-1,
                        "task_instruction": self.task_instruction,
                        "task_requirements": deepcopy(self.paper_requirements),
                        "implementation_choices": [{
                            "choice": "classify the unchanged model direction as top, lateral or custom",
                            "direction_source": "Qwen response approach_direction from current observation images",
                            "horizontal_z_tolerance": DIRECTION_ATOL,
                            "historical_reconstruction": False}],
                        "disabled_modules": ["HAA-RAG", "Scene Graph", "Recovery", "Episodic Memory"]}


class ObservedGeometryHeuristicPipeline(AgenticPipeline):
    """Historical heuristic formulas applied to measured public geometry."""
    def plan(self, target, objects, *, use_memory=True):
        _bound_target(self, target, objects)
        geometry = self.scene_context.get("observed_geometry", {}).get(target.name)
        if not isinstance(geometry, dict) or "half_extents_m" not in geometry:
            raise ValueError("Heuristic requires public observed_geometry[target].half_extents_m")
        size = np.asarray(geometry["half_extents_m"], dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("observed half_extents_m must be a positive finite 3-vector")
        for name in ("is_fragile", "is_deformable"):
            if name in geometry and type(geometry[name]) is not bool:
                raise ValueError(f"observed {name} must be boolean")
        force = (25. if geometry.get("is_fragile", False) or target.fragility > .3
                 else 30. if geometry.get("is_deformable", False) else 45.)
        strategy = {"synergy": "pinch" if max(size) < .025 else "power" if max(size) > .065 else "side",
                    "force_n": force, "aperture_m": float(np.clip(size[0]*2*1.2, .02, .08)),
                    "approach": "top", "approach_direction_world": [0., 0., -1.]}
        action = GraspAction(target.name, target.center_xyz_m, strategy,
                             {"active": False, "blocked": False, "reason": "geometry heuristic: no scene graph"},
                             "observed_geometry_heuristic")
        return action, {"profile": self.profile, "observation_id": self.bound_observation.observation_id,
                        "observed_geometry": deepcopy(geometry), "implementation_choices": [{
                            "choice": "historical size/fragility formulas use observer-supplied half-extents, not simulator truth",
                            "historical_reconstruction": False,
                            "reference": "historical_source/4f88288/run_full_experiments.py:_heuristic_grasp_action"}]}


def _validate_store(store):
    if not isinstance(store, ExperienceStore) or store.dimension != 768:
        raise ValueError("a nonempty 768-dimensional CLIP ExperienceStore is required")
    if not re.fullmatch(r"openai/clip-vit-large-patch14@sha256:[0-9a-fA-F]{64}", store.embedding_space):
        raise ValueError("store must identify the pinned CLIP ViT-L/14 weight SHA-256")
    if not store.records:
        raise ValueError("Full and single-module ablations require supplied outcome-labelled experiences")


def make_pipeline(profile, *, store=None, client=None, seed=0, path_validator=None):
    """Compose one canonical profile; never fabricate knowledge or model output."""
    profile = normalize_profile(profile)
    config = PipelineConfig()
    if profile in ("Heuristic", "VLM-Only"):
        config = PipelineConfig(max_retries=0, rag_enabled=False, scene_graph_enabled=False,
                                memory_enabled=False, recovery_enabled=False)
        cls = ObservedGeometryHeuristicPipeline if profile == "Heuristic" else QwenOnlyPipeline
        pipeline = cls([], config, seed=seed, path_validator=path_validator)
    else:
        _validate_store(store)
        changes = {"w/o HAA-RAG": "rag_enabled", "w/o Scene Graph": "scene_graph_enabled",
                   "w/o Recovery": "recovery_enabled", "w/o Episodic Memory": "memory_enabled"}
        if profile in changes:
            config = replace(config, **{changes[profile]: False})
        pipeline = ObservationBoundPipeline([], config, retriever=HAARetriever(store),
                                            seed=seed, path_validator=path_validator)
    pipeline.profile = profile
    pipeline.paper_requirements = {}
    pipeline.task_instruction = ""
    pipeline.bound_observation = None
    pipeline.grounding = None
    pipeline.audit_client = None if profile == "Heuristic" else AuditedQwenClient(client)
    pipeline.model_calls = [] if pipeline.audit_client is None else pipeline.audit_client.calls
    if profile not in ("Heuristic", "VLM-Only"):
        pipeline.reasoner = TaskAwareReasoner(pipeline.audit_client, pipeline)
    return pipeline


def bind_observation(pipeline, observation, instruction, *, grounding=None):
    """Bind public sensing only, copying depth/calibration without evaluator data."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("a nonempty task instruction is required")
    if not isinstance(observation.observation_id, str) or not observation.observation_id.strip():
        raise ValueError("a fresh public observation identity is required")
    objects = dict(observation.objects)
    if not objects or any(key != obj.name for key, obj in objects.items()):
        raise ValueError("public object keys must match their observed identities")
    if any(np.asarray(obj.center_xyz_m).shape != (3,) or not np.isfinite(obj.center_xyz_m).all()
           for obj in objects.values()):
        raise ValueError("public object positions must be finite 3-vectors")
    features = deepcopy(dict(observation.visual_embeddings))
    if pipeline.retriever is not None:
        if observation.embedding_space != pipeline.retriever.store.embedding_space:
            raise ValueError("observation CLIP encoder differs from the supplied knowledge encoder")
        for name in objects:
            vector = np.asarray(features.get(name), dtype=float)
            if vector.shape != (768,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
                raise ValueError("each public object needs a valid measured 768-dimensional CLIP feature")
    images = tuple(Path(path) for path in observation.images)
    if pipeline.audit_client is not None and (not images or any(not path.is_file() for path in images)):
        raise ValueError("model profiles require existing current-observation images")
    bound = SimpleNamespace(objects=objects, visual_embeddings=features,
                            embedding_space=observation.embedding_space,
                            scene_context=deepcopy(dict(observation.scene_context)),
                            images=images, observation_id=observation.observation_id)
    bound_grounding = None
    if grounding is not None:
        depth = np.asarray(grounding.depth_m, dtype=float).copy()
        intrinsics = np.asarray(grounding.intrinsics, dtype=float).copy()
        transform = np.asarray(grounding.camera_to_world, dtype=float).copy()
        if depth.ndim != 2 or not depth.size or not np.isfinite(depth).all() or np.any(depth < 0):
            raise ValueError("grounding requires finite nonnegative metric depth H x W")
        if not images:
            raise ValueError("metric depth grounding requires its corresponding first RGB image")
        from PIL import Image
        with Image.open(images[0]) as image:
            rgb_size = image.size
            image.verify()
        if rgb_size != (depth.shape[1], depth.shape[0]):
            raise ValueError("metric depth H x W must match the first current RGB image size")
        if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
                or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
                or not np.allclose(intrinsics[2], [0, 0, 1]) or abs(np.linalg.det(intrinsics)) < 1e-12):
            raise ValueError("grounding requires calibrated pinhole intrinsics")
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T@transform[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
            raise ValueError("grounding requires a proper rigid camera_to_world transform")
        bound_grounding = SimpleNamespace(depth_m=depth, intrinsics=intrinsics, camera_to_world=transform)
    pipeline.bound_observation, pipeline.grounding = bound, bound_grounding
    pipeline.visual_features = features
    pipeline.embedding_space = bound.embedding_space
    pipeline.scene_context = bound.scene_context
    pipeline.task_instruction = instruction
    if pipeline.reasoner is not None:
        pipeline.reasoner.images = list(images)
        pipeline.reasoner.target_images = {}
