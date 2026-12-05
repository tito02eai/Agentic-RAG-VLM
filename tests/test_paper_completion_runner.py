"""Offline runner-contract fixtures, never robot or benchmark observations.

The executor and kinematics below are deliberate software stubs. Their outputs
test record validation only and must never be used as experimental evidence.
"""

from copy import deepcopy

import numpy as np
import pytest

from agentic_rag_vlm.observation import PlanningObservation
from agentic_rag_vlm.pipeline import GraspAction
from agentic_rag_vlm.platform.kinematics import IkResult
from agentic_rag_vlm.quality import WEIGHTS
from reproducibility.iros2026.paper_completion.planning import make_pipeline
from reproducibility.iros2026.paper_completion.runner import ObservationPacket, _grasp_pose, run_trial
from reproducibility.iros2026.paper_completion.timing import summarize_timings
from scripts.agentic_framework import PublicObject


def observed(name, category):
    return PublicObject(name, (.4, 0., .7), category, "fixture", "graspable_body",
                        "organic", .1, "body", 1.)


class StubKinematics:
    """No geometric or physical computation is performed by this test double."""
    source_identity = {"model_path": "OFFLINE_SOFTWARE_STUB", "evidence_kind": "unit_fixture"}

    def __init__(self, *, success=True):
        self.success = success
        self.calls = []

    def ik(self, position, rotation, **kwargs):
        self.calls.append((deepcopy(position), np.asarray(rotation).copy()))
        return IkResult(self.success, np.zeros(7), 0. if self.success else 1.,
                        0., 1, message="unit fixture", within_limits=True)


class FixtureAdapter:
    """Explicitly labelled, in-memory test data; no real measurements."""
    def __init__(self, *, clearing=False, duplicate_observations=False,
                 feedback_mode="valid", image=None):
        self.objects = ({"c": observed("c", "cup"), "a": observed("a", "fruit"),
                         "w": observed("w", "cube")} if clearing else
                        {"a": observed("a", "fruit")})
        self.bindings = ({"ceramic_cup": "c", "apple": "a", "wood_cube": "w"}
                         if clearing else {"apple": "a"})
        self.destinations = {name: f"fixture_zone_{name}" for name in self.objects}
        self.duplicate_observations = duplicate_observations
        self.feedback_mode = feedback_mode
        self.image = image
        self.observed_count = 0
        self.executions = []

    def observe(self):
        self.observed_count += 1
        number = 1 if self.duplicate_observations else self.observed_count
        context = {"observed_geometry": {name: {"half_extents_m": [.02, .02, .02]}
                                          for name in self.objects}}
        observation = PlanningObservation(
            dict(self.objects), {}, "offline_fixture", f"fixture_pre_{number}", context,
            () if self.image is None else (self.image,),
        )
        return ObservationPacket(observation, "software_test", "unit-test data; not a measurement")

    def grasp_pose(self, action, packet):
        return {"tcp_rotation_world": np.diag([1., -1., -1.]).tolist(),
                "approach_direction_world": [0., 0., -1.], "source": "unit-test pose stub"}

    def execute(self, action, destination, joints, *, attempt_id, pre_observation_id):
        self.executions.append({"target": action.target, "destination": destination,
                                "attempt_id": attempt_id, "pre_observation_id": pre_observation_id})
        if self.feedback_mode == "raise":
            raise RuntimeError("unit-test executor error")
        post = "reused_post_id" if self.feedback_mode == "reused_post" else f"fixture_post_{len(self.executions)}"
        if self.feedback_mode == "stale_post":
            post = pre_observation_id
        receipt = {
            "success": True, "source": "unit-test feedback stub; no physics or real measurement",
            "attempt_id": attempt_id, "pre_observation_id": pre_observation_id,
            "post_observation_id": post, "observation_id": post,
            "quality_factors": {name: 1. for name in WEIGHTS},
            "placement_verified": True, "completed_target": action.target,
            "completed_destination": destination,
        }
        if self.feedback_mode == "wrong_attempt":
            receipt["attempt_id"] = "an_unrelated_attempt"
        elif self.feedback_mode == "wrong_target":
            receipt["completed_target"] = "another_target"
        elif self.feedback_mode == "nan_quality":
            receipt["quality_factors"]["grip_security"] = float("nan")
        return receipt


def run_fixture(adapter=None, *, kinematics=None, pipeline=None, clearing=False):
    adapter = adapter or FixtureAdapter(clearing=clearing)
    config = {"task_id": "LH_clear_table" if clearing else "SG_apple", "seed": 7,
              "observation_origin": "software_test", "warmup": False}
    result = run_trial(config, pipeline or make_pipeline("Heuristic"), adapter,
                       kinematics or StubKinematics())
    return result, adapter


def test_valid_stub_trial_records_attempt_feedback_and_disjoint_timing():
    result, adapter = run_fixture()
    assert result["status"] == "evaluated" and result["task_success"] is True
    assert len(result["attempts"]) == len(adapter.executions) == 1
    assert result["attempts"][0]["execution_started"] is True
    assert result["attempts"][0]["feedback"]["source"].startswith("unit-test")
    assert result["evidence_kind"] == "software_contract_test"
    assert summarize_timings([result["timing"]])["included_trials"] == 1


def test_ik_failure_never_calls_executor_and_preserves_partial_attempt():
    kinematics = StubKinematics(success=False)
    result, adapter = run_fixture(kinematics=kinematics)
    assert result["status"] == "incomplete" and result["task_success"] is None
    assert adapter.executions == []
    assert result["attempts"][0]["execution_started"] is False
    assert result["attempts"][0]["ik"]["success"] is False
    assert result["timing"]["status"] == "error"


def test_executor_exception_preserves_started_flag_and_returns_json_safe_record():
    result, adapter = run_fixture(FixtureAdapter(feedback_mode="raise"))
    assert len(adapter.executions) == 1
    assert result["status"] == "incomplete"
    assert result["attempts"][0]["execution_started"] is True
    assert result["error"]["type"] == "RuntimeError"
    assert summarize_timings([result["timing"]])["error_trials"] == 1


@pytest.mark.parametrize("mode", ["stale_post", "wrong_attempt", "nan_quality"])
def test_stale_unrelated_or_nonfinite_feedback_cannot_complete_trial(mode):
    result, _ = run_fixture(FixtureAdapter(feedback_mode=mode))
    assert result["status"] == "incomplete"
    assert result["task_success"] is None
    assert "error" in result


def test_long_horizon_reobserves_before_each_new_subgoal():
    result, adapter = run_fixture(clearing=True)
    assert result["task_success"] is True
    assert adapter.observed_count == 3
    assert [row["observation_id"] for row in result["attempts"]] == [
        "fixture_pre_1", "fixture_pre_2", "fixture_pre_3"]
    assert len({row["attempt_id"] for row in adapter.executions}) == 3


def test_long_horizon_rejects_reused_post_execution_identity():
    result, adapter = run_fixture(FixtureAdapter(clearing=True, feedback_mode="reused_post"), clearing=True)
    assert len(adapter.executions) == 2
    assert result["status"] == "incomplete" and result["task_success"] is None
    assert "error" in result


def test_long_horizon_rejects_relabelled_stale_observation():
    result, adapter = run_fixture(FixtureAdapter(clearing=True, duplicate_observations=True), clearing=True)
    assert len(adapter.executions) == 1
    assert result["status"] == "incomplete"
    assert "unique ID" in result["error"]["message"]


def test_placement_for_wrong_target_cannot_complete_long_horizon_task():
    result, _ = run_fixture(FixtureAdapter(clearing=True, feedback_mode="wrong_target"), clearing=True)
    assert result["status"] == "evaluated" and result["task_success"] is False


def test_error_outside_timed_phase_remains_summarizable():
    adapter = FixtureAdapter()
    adapter.bindings = {"apple": "missing_identity"}
    result, _ = run_fixture(adapter)
    assert result["status"] == "incomplete" and "error" in result
    assert summarize_timings([result["timing"]])["included_trials"] == 1


def test_reusing_pipeline_does_not_mix_previous_trial_call_receipts():
    pipeline = make_pipeline("Heuristic")
    original_plan = pipeline.plan
    def record_fixture_call(*args, **kwargs):
        pipeline.model_calls.append({"source": "unit-test logging fixture; no model call"})
        return original_plan(*args, **kwargs)
    pipeline.plan = record_fixture_call
    first, _ = run_fixture(pipeline=pipeline)
    second, _ = run_fixture(pipeline=pipeline)
    assert first["task_success"] is True and second["task_success"] is True
    assert len(first["model_calls"]) == len(second["model_calls"]) == 1
    assert pipeline.plan is record_fixture_call


def test_input_asset_is_only_read_and_never_overwritten(tmp_path):
    asset = tmp_path / "unit_fixture.bytes"
    source_bytes = b"OFFLINE FIXTURE ONLY, NOT A PAPER IMAGE"
    asset.write_bytes(source_bytes)
    result, _ = run_fixture(FixtureAdapter(image=asset))
    assert result["task_success"] is True
    assert asset.read_bytes() == source_bytes
    assert sorted(path.name for path in tmp_path.iterdir()) == [asset.name]


def test_full_oblique_tcp_pose_matches_explicit_approach():
    adapter = FixtureAdapter()
    packet = adapter.observe()
    c = float(np.sqrt(.5))
    rotation = np.array([[c, 0., c], [0., -1., 0.], [c, 0., -c]])
    direction = rotation[:, 2].tolist()
    adapter.grasp_pose = lambda action, packet: {
        "tcp_rotation_world": rotation.tolist(), "approach_direction_world": direction,
        "source": "unit-test explicit oblique action; no physical pose",
    }
    action = GraspAction("a", (.4, 0., .7), {
        "approach": "custom", "approach_direction_world": direction,
    }, {}, "unit-test Qwen-style action fixture")
    actual, _ = _grasp_pose(adapter, action, packet)
    assert np.allclose(actual, rotation)


def test_executor_cannot_silently_change_proposed_approach():
    adapter = FixtureAdapter()
    action = GraspAction("a", (.4, 0., .7), {
        "approach_direction_world": [1., 0., 0.],
    }, {}, "unit-test mismatch fixture")
    with pytest.raises(ValueError, match="changes the proposed"):
        _grasp_pose(adapter, action, adapter.observe())
