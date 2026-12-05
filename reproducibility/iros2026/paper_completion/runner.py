"""Adapter-based, source-labelled trials for the completed paper protocol.

Importing this module does not call a model or start a simulator. A caller must
explicitly supply public observations, calibrated robot frames and an executor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from agentic_rag_vlm.constraints import compile_constraints
from agentic_rag_vlm.memory import EpisodicMemory
from agentic_rag_vlm.observation import PlanningObservation
from agentic_rag_vlm.quality import QualityFactors
from .metrics import evaluate_constraints, summarize_constraint_trials
from .tasks import build_paper_task
from .timing import PhaseTimer


@dataclass(frozen=True)
class ObservationPacket:
    """A public perception result and the origin of its data.

    ``grounding`` has depth_m/intrinsics/camera_to_world for VLM-only pixel
    grounding. It must not contain an evaluator's privileged object poses.
    Image files and source records belong to the input archive, not a generated
    substitute for the historical paper observations.
    """

    planning: PlanningObservation
    origin: str
    source: str
    grounding: Any = None
    grounding_provenance: Mapping[str, Any] = field(default_factory=dict)


class TimedClient:
    """Time the completed remote request, including transport and decoding."""

    def __init__(self, client, timer: PhaseTimer):
        self.client, self.timer = client, timer

    def infer(self, images, prompt):
        with self.timer.phase("model"):
            return self.client.infer(images, prompt)


def _finite_json(value):
    # A record must be portable, with no NaN, Python object repr or hidden array.
    json.dumps(value, ensure_ascii=False, allow_nan=False)
    return value


def _packet_record(packet: ObservationPacket):
    obs = packet.planning
    images = [{"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
              for path in obs.images]
    record = {
        "observation_id": obs.observation_id, "origin": packet.origin, "source": packet.source,
        "objects": {name: asdict(obj) for name, obj in obs.objects.items()},
        "scene_context": dict(obs.scene_context), "images": images,
        "embedding_space": obs.embedding_space,
        "visual_embeddings": dict(obs.visual_embeddings),
        "grounding_provenance": dict(packet.grounding_provenance),
    }
    if packet.grounding is not None:
        geometry = packet.grounding
        depth = np.asarray(geometry.depth_m)
        if depth.ndim != 2 or depth.dtype.kind not in "uif" or not np.isfinite(depth).all() or np.any(depth < 0):
            raise ValueError("Grounding needs nonnegative, finite metric H x W depth.")
        record["grounding"] = {
            "depth_shape": list(depth.shape), "depth_dtype": str(depth.dtype),
            "depth_array_sha256": hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest(),
            "intrinsics": np.asarray(geometry.intrinsics).tolist(),
            "camera_to_world": np.asarray(geometry.camera_to_world).tolist(),
        }
    return _finite_json(record)


def _grasp_pose(adapter, action, packet):
    """Require an explicit roll/jaw-axis convention, beyond an approach vector."""
    pose = dict(adapter.grasp_pose(action, packet))
    rotation = np.asarray(pose.get("tcp_rotation_world"), dtype=float)
    direction = np.asarray(pose.get("approach_direction_world"), dtype=float)
    if (rotation.shape != (3, 3) or direction.shape != (3,)
            or not np.isfinite(rotation).all() or not np.isfinite(direction).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
            or not np.isclose(np.linalg.norm(direction), 1, atol=1e-6)
            or not np.allclose(rotation[:, 2], direction, atol=1e-6)
            or not isinstance(pose.get("source"), str) or not pose["source"].strip()):
        raise ValueError("Declare a proper full TCP rotation, +Z approach axis and pose source.")
    proposed = action.strategy.get("approach_direction_world")
    if proposed is not None and not np.allclose(direction, proposed, atol=1e-6):
        raise ValueError("Executor pose changes the proposed world approach direction.")
    approach = action.strategy.get("approach")
    if approach == "top" and not np.allclose(direction, [0, 0, -1], atol=1e-6):
        raise ValueError("A top-grasp proposal needs a downward world approach.")
    if approach in {"side", "lateral"} and abs(direction[2]) > 1e-6:
        raise ValueError("A side-grasp proposal needs a horizontal world approach.")
    return rotation, {"tcp_rotation_world": rotation.tolist(),
                      "approach_direction_world": direction.tolist(), "source": pose["source"],
                      "approach_axis_convention": "TCP +Z points along world approach"}


def run_trial(config, pipeline, adapter, kinematics, *, timer=None):
    """Execute one explicitly requested NEW trial, preserving error receipts.

    Adapter contract: bindings/destinations, observe()->ObservationPacket,
    grasp_pose(action, packet)->full pose, execute(action,destination,joints,
    *,attempt_id,pre_observation_id)->sourced feedback. Sorting additionally
    declares sorting_targets/sort_order.
    No adapter is shipped that invents historical scenes or model responses.
    """
    from .planning import QwenOnlyPipeline, bind_observation

    timer = timer or PhaseTimer(warmup=config.get("warmup", False))
    evidence_kind = ("software_contract_test" if config["observation_origin"] == "software_test"
                     else "new_paper_protocol_trial")
    record = {"schema_version": 1, "evidence_kind": evidence_kind,
              "implementation_date": "2026-12-06", "config": dict(config),
              "observations": [], "attempts": [], "subgoals": [], "task_success": None,
              "status": "incomplete", "kinematics": kinematics.source_identity}
    assessment_rows, seen_ids, feedback_ids, completed = [], set(), set(), set()
    model_call_start = len(getattr(pipeline, "model_calls", []))
    if pipeline.reasoner is not None:
        pipeline.reasoner.calls.clear()
    pipeline.memory = EpisodicMemory()  # Never transfer successful answers between paired trials.
    original_plan = pipeline.plan

    def measured_plan(*args, **kwargs):
        if isinstance(pipeline, QwenOnlyPipeline):
            return original_plan(*args, **kwargs)  # Model phase is timed by TimedClient.
        with timer.phase("planning"):
            return original_plan(*args, **kwargs)

    pipeline.plan = measured_plan
    latest = None

    def observe():
        nonlocal latest
        with timer.phase("observe"):
            packet = adapter.observe()
            if not isinstance(packet, ObservationPacket) or not isinstance(packet.planning, PlanningObservation):
                raise ValueError("The adapter must supply a public ObservationPacket.")
            obs = packet.planning
            if (not obs.observation_id or obs.observation_id in seen_ids
                    or packet.origin != config["observation_origin"]
                    or not isinstance(packet.source, str) or not packet.source.strip()):
                raise ValueError("Every fresh observation needs a unique ID and a matching declared origin/source.")
            seen_ids.add(obs.observation_id)
            record["observations"].append(_packet_record(packet))
            latest = packet
        return obs

    try:
        initial = observe()
        task_plan = build_paper_task(
            config["task_id"], initial.objects, adapter.bindings, adapter.destinations,
            sorting_targets=getattr(adapter, "sorting_targets", None),
            sort_order=getattr(adapter, "sort_order", None),
            relations=initial.scene_context.get("relations", ()),
        )
        record["task_protocol"] = task_plan.to_dict()
        task = task_plan.task
        pipeline.paper_requirements = dict(task_plan.execution_requirements)
        pending = list(task.subgoals)
        while pending:
            if record["subgoals"]:
                observe()
            obs = latest.planning
            bind_observation(pipeline, obs, task.instruction, grounding=latest.grounding)
            pairs = (task_plan.execution_requirements["prerequisite_pairs"]
                     if pipeline.config.scene_graph_enabled else [])
            candidates = pending if task.reorderable else pending[:1]
            selected = next((goal for goal in candidates if goal.target in obs.objects and all(
                pair["before"] in completed for pair in pairs if pair["after"] == goal.target)), None)
            if selected is None:
                raise ValueError("No observed subgoal satisfies the declared ordering/prerequisites.")

            def fresh_observer():
                fresh = observe()
                bind_observation(pipeline, fresh, task.instruction, grounding=latest.grounding)
                return fresh

            def execute(action):
                packet = latest
                attempt_id = f"{config['task_id']}:{config['seed']}:attempt:{len(record['attempts'])}"
                attempt = {"attempt_id": attempt_id, "observation_id": packet.planning.observation_id,
                           "action": action.to_dict(), "destination": selected.destination,
                           "execution_started": False}
                record["attempts"].append(attempt)
                with timer.phase("kinematics"):
                    rotation, pose = _grasp_pose(adapter, action, packet)
                    attempt["pose"] = pose
                    solved = kinematics.ik(action.position_xyz_m, rotation)
                    attempt["ik"] = {"success": bool(solved.success),
                                     "joints_rad": np.asarray(solved.joints_rad).tolist(),
                                     "position_error_m": float(solved.position_error_m),
                                     "orientation_error_rad": float(solved.orientation_error_rad),
                                     "within_limits": bool(solved.within_limits), "message": solved.message}
                    if not solved.success or not solved.within_limits:
                        raise ValueError("This bounded IK solve found no pose within the configured tolerances.")
                with timer.phase("execution"):
                    attempt["execution_started"] = True
                    raw = dict(adapter.execute(
                        action, selected.destination, solved.joints_rad.copy(), attempt_id=attempt_id,
                        pre_observation_id=packet.planning.observation_id,
                    ))
                    attempt["feedback"] = _finite_json(raw)
                with timer.phase("verification"):
                    if (type(raw.get("success")) is not bool
                            or not isinstance(raw.get("source"), str) or not raw["source"].strip()
                            or raw.get("attempt_id") != attempt_id
                            or raw.get("pre_observation_id") != packet.planning.observation_id
                            or not isinstance(raw.get("post_observation_id"), str)
                            or not raw["post_observation_id"].strip()
                            or raw["post_observation_id"] in seen_ids | feedback_ids
                            or raw.get("observation_id") != raw["post_observation_id"]):
                        raise ValueError("Execution requires an explicit success flag and sourced feedback identity.")
                    feedback_ids.add(raw["post_observation_id"])
                    factors = QualityFactors(**raw["quality_factors"])
                    if any(type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1
                           for value in asdict(factors).values()):
                        raise ValueError("Provide all seven actual finite [0,1] quality factors.")
                    # External evaluation is identical for every configuration;
                    # an ablation cannot disable the evaluator's constraints.
                    required = compile_constraints(
                        packet.planning.objects[action.target], packet.planning.objects,
                        packet.planning.scene_context, enabled=True,
                    )
                    assessment = evaluate_constraints(required, raw)
                    assessment_rows.append(assessment)
                    attempt["constraint_evaluation"] = assessment
                    effective = dict(raw)
                    if assessment["status"] == "unverified":
                        raise ValueError("Executed active constraints have no post-execution evidence.")
                    effective["success"] &= assessment["status"] != "failed"
                    if task.protected_objects:
                        if type(raw.get("protected_objects_unchanged")) is not bool:
                            raise ValueError("The task requires a measured protected-object check.")
                        effective["success"] &= raw["protected_objects_unchanged"]
                    if task_plan.execution_requirements["required_approach"] == "side":
                        measured = raw.get("measurements", {}).get("approach_direction")
                        vector = np.asarray(measured, dtype=float)
                        if vector.shape != (3,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1):
                            raise ValueError("Side-task evaluation needs the measured world approach direction.")
                        effective["success"] &= bool(abs(vector[2]) <= 1e-6)
                    if task_plan.protocol["group"] == "LH":
                        if type(raw.get("placement_verified")) is not bool:
                            raise ValueError("Long-horizon completion requires an explicit placement check.")
                        placement = (raw["placement_verified"] and raw.get("completed_target") == selected.target
                                     and raw.get("completed_destination") == selected.destination)
                        effective["success"] &= placement
                    attempt["effective_success"] = bool(effective["success"])
                    return effective

            result = pipeline.run(
                f"{config['task_id']}:{config['seed']}:{selected.target}",
                obs.objects[selected.target], obs.objects, execute, observer=fresh_observer,
            )
            record["subgoals"].append({"target": selected.target, "destination": selected.destination,
                                       "result": result})
            if not result["success"]:
                record.update(task_success=False, status="evaluated")
                break
            completed.add(selected.target)
            pending.remove(selected)
        else:
            record.update(task_success=True, status="evaluated")
    except Exception as error:
        record["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        pipeline.plan = original_plan
        record["model_calls"] = list(getattr(pipeline, "model_calls", []))[model_call_start:]
        record["constraints"] = summarize_constraint_trials([assessment_rows])
        record["timing"] = timer.finish()
        record["timing"]["trial_status"] = "error" if "error" in record else record["status"]
    return _finite_json(record)
