"""Offline geometry and logging fixtures for the new Qwen evaluation bridge.

No model is called and fixture outcomes are not experiment evidence.
"""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from agentic_rag_vlm.qwen_adapter import VLMResult
from reproducibility.iros2026 import qwen_evaluation as bridge
from reproducibility.iros2026 import run_qwen_only as runner


@pytest.fixture
def row(tmp_path):
    Image.new("RGB", (4, 3), "white").save(tmp_path / "rgb.png")
    Image.new("RGB", (4, 3), "gray").save(tmp_path / "depth.png")
    np.save(tmp_path / "metric.npy", np.full((3, 4), .2))
    return {
        "task_id": "SG_cup", "trial_id": 0, "origin": "new_render",
        "rgb": "rgb.png", "depth": "depth.png",
        "metric_depth": {"path": "metric.npy", "scale_to_m": 1.0},
        "camera": {
            "intrinsics": [[10, 0, 1], [0, 10, 1], [0, 0, 1]],
            "camera_to_world": [[1, 0, 0, .45], [0, -1, 0, 0],
                                [0, 0, -1, .825], [0, 0, 0, 1]],
        },
        "evaluator": {
            "seed": 9, "target_id": 0, "target_aliases": ["ceramic cup"],
            "objects": [{"name": "cup", "category": "cup",
                         "position": [.45, 0, .625], "size": [.03, .03, .04]}],
        },
    }


def reply(**changes):
    action = {"target": "cup", "contact_pixel_xy": [1, 1],
              "approach_direction": [0, 0, -1], "gripper_width_m": .06,
              "force_n": 30, "grasp_type": "power"}
    action.update(changes)
    return VLMResult(action, json.dumps(action), 10, "Qwen/Qwen3-VL-8B-Instruct",
                     "Qwen/Qwen3-VL-8B-Instruct", {"completion_tokens": 30})


def prepared(row, tmp_path):
    return bridge.prepare_evaluation(row, tmp_path, (4, 3), {"group": "SG"})


def test_contact_pixel_and_metric_depth_determine_world_position(row, tmp_path):
    inputs = prepared(row, tmp_path)
    action, _ = bridge.action_from_reply(reply().parsed, inputs)
    shifted, _ = bridge.action_from_reply(reply(contact_pixel_xy=[2, 1]).parsed, inputs)
    assert action.target_position == pytest.approx([.45, 0, .625])
    assert shifted.target_position == pytest.approx([.47, 0, .625])
    row["evaluator"]["objects"][0]["position"] = [100, 100, 100]
    unchanged, _ = bridge.action_from_reply(reply().parsed, prepared(row, tmp_path))
    assert unchanged.target_position == pytest.approx(action.target_position)


@pytest.mark.parametrize("fields", [
    {"contact_pixel_xy": [1000, 500]},
    {"contact_pixel_xy": [float("nan"), 1]},
    {"approach_direction": [0, 0, -10]},
    {"gripper_width_m": float("inf")},
    {"gripper_width_m": .1},
    {"force_n": -1},
    {"grasp_type": "invented"},
])
def test_invalid_model_actions_have_no_truth_fallback(row, tmp_path, fields):
    with pytest.raises(ValueError):
        bridge.action_from_reply(reply(**fields).parsed, prepared(row, tmp_path))


def test_missing_depth_at_model_contact_is_rejected(row, tmp_path):
    values = np.full((3, 4), .2)
    values[1, 1] = 0
    np.save(tmp_path / "metric.npy", values)
    with pytest.raises(ValueError, match="no valid metric depth"):
        bridge.action_from_reply(reply().parsed, prepared(row, tmp_path))


def test_16bit_depth_scale_and_resolution_are_checked(row, tmp_path):
    Image.fromarray(np.full((3, 4), 200, dtype=np.uint16)).save(tmp_path / "depth16.png")
    row["metric_depth"] = {"path": "depth16.png", "scale_to_m": .001}
    assert prepared(row, tmp_path).depth_m[0, 0] == pytest.approx(.2)
    np.save(tmp_path / "metric.npy", np.ones((2, 4)))
    row["metric_depth"] = {"path": "metric.npy", "scale_to_m": 1}
    with pytest.raises(ValueError, match="matching RGB"):
        prepared(row, tmp_path)


def test_long_horizon_snapshot_is_rejected(row, tmp_path):
    with pytest.raises(ValueError, match="fresh observations"):
        bridge.prepare_evaluation(row, tmp_path, (4, 3), {"group": "LH"})


def test_invalid_calibration_is_rejected(row, tmp_path):
    row["camera"]["camera_to_world"][0][0] = -1
    with pytest.raises(ValueError, match="proper rigid transform"):
        prepared(row, tmp_path)


def test_evaluation_uses_response_action_and_archived_executor(row, tmp_path, monkeypatch):
    inputs = prepared(row, tmp_path)
    seen = []
    success = object()

    class Simulator:
        def __init__(self, seed):
            assert seed == row["evaluator"]["seed"]

        def add_object(self, **obj):
            assert obj["name"] == "cup"

        def execute_grasp(self, action, target_id):
            seen.append(action)
            assert target_id == 0
            return success, {"quality": .8}

    original = bridge.archived_scorer()
    success = SimpleNamespace(value="success")
    fake = SimpleNamespace(FrankaSimulator=Simulator, GraspAction=original.GraspAction,
                           GraspOutcome=SimpleNamespace(SUCCESS=success))
    monkeypatch.setattr(bridge, "archived_scorer", lambda: fake)
    result = bridge.evaluate_reply(reply(contact_pixel_xy=[2, 1], force_n=23), inputs)
    assert result["success"] and result["factors"]["quality"] == .8
    assert seen[0].target_position == pytest.approx([.47, 0, .625])
    assert seen[0].force == 23


def test_unverified_response_never_executes(row, tmp_path):
    with pytest.raises(ValueError, match="identifying Qwen"):
        bridge.evaluate_reply(replace(reply(), response_model="unknown-model"), prepared(row, tmp_path))


def test_wrong_named_target_is_an_explicit_task_failure(row, tmp_path):
    result = bridge.evaluate_reply(reply(target="vase"), prepared(row, tmp_path))
    assert result["status"] == "target_mismatch"
    assert result["success"] is False
    assert "factors" not in result


@pytest.mark.parametrize("contact", [[1000, 1000], [float("nan"), 1]])
def test_cli_retains_raw_response_and_error_denominators(row, tmp_path, monkeypatch, contact):
    manifest = tmp_path / "observations.json"
    manifest.write_text(json.dumps([row]), encoding="utf-8")
    output = tmp_path / "result.jsonl"
    captured = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def infer(self, images, prompt):
            captured.append(prompt)
            return reply(contact_pixel_xy=contact)

    monkeypatch.setattr(runner, "OpenAICompatibleQwenVL", Client)
    monkeypatch.setattr("sys.argv", ["run_qwen_only.py", "--observations", str(manifest),
                                    "--evaluate", "--output", str(output)])
    runner.main()
    case, summary = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert case["status"] == "invalid_model_action"
    assert case["reply"]["raw_text"] == reply(contact_pixel_xy=contact).raw_text
    assert case["evidence_kind"] == "new_model_analytical_reconstruction"
    assert summary["attempted_cases"] == 1 and summary["executed_cases"] == 0
    assert summary["invalid_action_cases"] == 1
    assert "target_position" not in captured[0] and "objects" not in captured[0]
    assert "original RGB pixel coordinates" in captured[0]
    assert "unit vector in the robot world frame" in captured[0]


def test_proposal_only_mode_accepts_the_existing_manifest(row, tmp_path, monkeypatch):
    for key in ("metric_depth", "camera", "evaluator"):
        del row[key]
    manifest = tmp_path / "observations.json"
    manifest.write_text(json.dumps([row]), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["run_qwen_only.py", "--observations", str(manifest), "--check-inputs"])
    runner.main()
