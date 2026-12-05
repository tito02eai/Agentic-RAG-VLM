"""Offline input-contract tests using temporary files, never experiment runs."""
import builtins
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest

from reproducibility.iros2026.paper_completion.input_validation import (
    PROFILES, REPO_ROOT, normalize_profile, validate_run_config,
)


def identity():
    return [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def config(tmp_path, profile="Full"):
    value = {
        "schema_version": 1, "task_id": "SG_cup", "profile": profile,
        "seed": 123, "observation_origin": "software_test",
        "adapter": "never_import_this_adapter:make_adapter",
        "output": str(tmp_path / "new_parent" / "trial.json"),
        "robot": {
            "world_from_base": identity(), "attachment_to_tcp": identity(),
            "tcp_source": "software_test:explicit_identity_fixture",
        },
    }
    if profile != "Heuristic":
        value.update(model="Qwen/Qwen3-VL-8B-Instruct", endpoint="http://localhost:8000/v1")
    if profile not in {"VLM-Only", "Heuristic"}:
        store = tmp_path / "store.fixture"
        # Deliberately not a model/store format: config checking hashes bytes
        # but must not decode data or construct the runtime store.
        payload = b"offline validation fixture, not experiment data"
        store.write_bytes(payload)
        value.update(experience_store=str(store), experience_store_origin="new_reconstruction",
                     experience_store_sha256=hashlib.sha256(payload).hexdigest())
    return value


def test_valid_effective_config_is_serializable_independent_and_read_only(tmp_path):
    value = config(tmp_path)
    value["adapter_config"] = {"input": "fixture.json", "api_key_env": "MY_SERVICE_API_KEY", "limit": 2}
    value["api_key"] = "accidental-input-must-not-be-echoed"
    result = validate_run_config(value)
    assert result["profile"] == "Full"
    assert result["warmup"] is False
    assert "accidental" not in json.dumps(result)
    assert result["adapter_config"] == value["adapter_config"]
    value["adapter_config"]["limit"] = 9
    assert result["adapter_config"]["limit"] == 2
    assert not Path(result["output"]).parent.exists()
    assert "never_import_this_adapter" not in sys.modules


@pytest.mark.parametrize("profile", PROFILES)
def test_all_seven_protocol_profiles(tmp_path, profile):
    result = validate_run_config(config(tmp_path, profile))
    assert result["profile"] == profile


@pytest.mark.parametrize("alias,canonical", [
    ("full", "Full"), ("no_recovery", "w/o Recovery"),
    ("w/o Reflection", "w/o Recovery"), ("no_memory", "w/o Episodic Memory"),
    ("w/o Memory", "w/o Episodic Memory"), ("no_scene_graph", "w/o Scene Graph"),
    ("no_rag", "w/o HAA-RAG"), ("vlm_only", "VLM-Only"),
])
def test_profile_aliases_match_planning(alias, canonical):
    # Planning may import lightweight core definitions; the validator itself
    # deliberately does not import them during --check-config.
    from reproducibility.iros2026.paper_completion.planning import normalize_profile as planning_normalize
    assert normalize_profile(alias) == planning_normalize(alias) == canonical


@pytest.mark.parametrize("key,value", [
    ("schema_version", True), ("schema_version", 2),
    ("task_id", "SG_invented"), ("profile", "invented"),
    ("seed", True), ("seed", -1), ("seed", 2**32), ("seed", 1.5),
    ("observation_origin", "historical_reproduction"), ("observation_origin", []),
    ("warmup", "false"),
])
def test_rejects_invalid_declarations(tmp_path, key, value):
    declared = config(tmp_path)
    declared[key] = value
    with pytest.raises(ValueError):
        validate_run_config(declared)


@pytest.mark.parametrize("seed", [0, 2**32 - 1])
def test_uint32_boundary_seeds(tmp_path, seed):
    declared = config(tmp_path)
    declared["seed"] = seed
    assert validate_run_config(declared)["seed"] == seed


@pytest.mark.parametrize("adapter", [
    "mod", "mod:factory:extra", "mod():factory", "mod..sub:factory",
    "mod:factory()", "mod:obj.factory", "1mod:factory", "for:factory", "mod:class",
])
def test_adapter_requires_plain_module_and_factory_identifiers(tmp_path, adapter):
    declared = config(tmp_path)
    declared["adapter"] = adapter
    with pytest.raises(ValueError, match="module:factory"):
        validate_run_config(declared)


@pytest.mark.parametrize("endpoint", [
    "file:///tmp/service", "https:///missing-host", "http://user:pass@localhost/v1",
    "http://@localhost/v1", "https://localhost:99999/v1", "https://localhost:0/v1",
    "https://localhost/v1?api_key=literal", "https://localhost/v1#fragment",
])
def test_endpoint_rejects_invalid_urls_and_embedded_credentials(tmp_path, endpoint):
    declared = config(tmp_path)
    declared["endpoint"] = endpoint
    with pytest.raises(ValueError, match="endpoint"):
        validate_run_config(declared)


def test_model_must_explicitly_identify_paper_model(tmp_path):
    declared = config(tmp_path)
    declared["model"] = "Qwen/Qwen3-VL-4B-Instruct"
    with pytest.raises(ValueError, match="Qwen3-VL-8B"):
        validate_run_config(declared)
    declared["model"] = "Qwen3-VL-8B"
    assert validate_run_config(declared)["model"] == "Qwen3-VL-8B"


@pytest.mark.parametrize("profile", ["Full", "w/o HAA-RAG"])
def test_full_and_no_rag_require_fingerprinted_store_without_decoding(tmp_path, profile):
    declared = config(tmp_path, profile)
    assert validate_run_config(declared)["experience_store_origin"] == "new_reconstruction"
    declared["experience_store_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not match"):
        validate_run_config(declared)
    del declared["experience_store"]
    with pytest.raises(ValueError, match="experience_store"):
        validate_run_config(declared)


@pytest.mark.parametrize("profile", ["VLM-Only", "Heuristic"])
def test_no_store_profiles_reject_any_store_fields(tmp_path, profile):
    declared = config(tmp_path, profile)
    declared["experience_store_origin"] = "archived"
    with pytest.raises(ValueError, match="must not declare"):
        validate_run_config(declared)


def test_store_origin_and_sha_are_required(tmp_path):
    declared = config(tmp_path)
    declared["experience_store_origin"] = " "
    with pytest.raises(ValueError, match="experience_store_origin"):
        validate_run_config(declared)
    declared["experience_store_origin"] = "archived"
    declared["experience_store_sha256"] = "invalid"
    with pytest.raises(ValueError, match="SHA-256"):
        validate_run_config(declared)


@pytest.mark.parametrize("protected", [
    "historical_source", "paper", "results", "reproducibility/thesis-review-20261204",
    "reproducibility/iros2026/recovered_inputs_20261205",
])
def test_output_cannot_target_protected_history(tmp_path, protected):
    declared = config(tmp_path)
    declared["output"] = str(REPO_ROOT / protected / "not_created.fixture.json")
    with pytest.raises(ValueError, match="protected historical"):
        validate_run_config(declared)


def test_existing_output_or_nondirectory_parent_rejected_and_new_external_allowed(tmp_path):
    declared = config(tmp_path)
    occupied = tmp_path / "occupied.fixture"
    occupied.write_text("keep", encoding="utf-8")
    declared["output"] = str(occupied)
    with pytest.raises(ValueError, match="nonexistent"):
        validate_run_config(declared)
    declared["output"] = str(occupied / "trial.json")
    with pytest.raises(ValueError, match="parent"):
        validate_run_config(declared)
    declared["output"] = str(tmp_path / "external" / "trial.json")
    result = validate_run_config(declared)
    assert not Path(result["output"]).parent.exists()
    assert occupied.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("matrix", [
    [[1]], [[1, 0, 0, 0]] * 4,
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
    [[1, 0, 0, float("nan")], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    [[True, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    [[1, 0, 0, 10**400], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
])
def test_robot_transforms_must_be_finite_rigid_matrices(tmp_path, matrix):
    declared = config(tmp_path)
    declared["robot"]["world_from_base"] = matrix
    with pytest.raises(ValueError, match="robot.world_from_base"):
        validate_run_config(declared)


def test_tcp_transform_and_explicit_source_are_required(tmp_path):
    declared = config(tmp_path)
    declared["robot"]["attachment_to_tcp"][0][3] = .1034
    result = validate_run_config(declared)
    assert result["robot"]["attachment_to_tcp"][0][3] == .1034
    del declared["robot"]["tcp_source"]
    with pytest.raises(ValueError, match="tcp_source"):
        validate_run_config(declared)


@pytest.mark.parametrize("settings", [
    {"api_key": "not-a-real-secret"}, {"headers": {"Authorization": "not-a-real-secret"}},
    {"x": float("inf")}, {"x": (1, 2)}, {"x": Path("fixture")},
    {"api_key_env": "not an env var"}, {1: "non-string-key"},
])
def test_adapter_config_is_finite_json_without_literal_credentials(tmp_path, settings):
    declared = config(tmp_path)
    declared["adapter_config"] = settings
    with pytest.raises(ValueError):
        validate_run_config(declared)


def test_cli_check_config_does_not_import_adapter_model_or_create_output(tmp_path, monkeypatch, capsys):
    from reproducibility.iros2026.run_paper_completion import main

    declared = config(tmp_path, "Heuristic")
    declared["output"] = "fresh/subdir/trial.json"
    settings = tmp_path / "config.fixture.json"
    settings.write_text(json.dumps(declared), encoding="utf-8")
    original_import = importlib.import_module
    original_builtin_import = builtins.__import__

    def guarded_import(name, package=None):
        assert name != "never_import_this_adapter", "--check-config must not import adapter"
        return original_import(name, package)

    def guarded_builtin_import(name, *args, **kwargs):
        assert not name.startswith(("agentic_rag_vlm", "torch", "transformers")), "--check-config must not import model/runtime modules"
        return original_builtin_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", guarded_import)
    monkeypatch.setattr(builtins, "__import__", guarded_builtin_import)
    assert main(["--config", str(settings), "--check-config"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["model_called"] is False
    assert receipt["adapter_imported"] is False
    assert receipt["experiment_executed"] is False
    assert receipt["effective_config"]["adapter_config"] == {}
    assert receipt["effective_config"]["warmup"] is False
    assert receipt["effective_config"]["output"] == str((tmp_path / declared["output"]).resolve())
    assert not (tmp_path / "fresh").exists()
