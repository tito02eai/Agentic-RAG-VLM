"""Offline regression fixtures for the reconstructed CLIP protocol.

The small vectors and generated PNGs in these tests are software fixtures.
They are never saved as model features or reported as paper experiment data.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from agentic_rag_vlm.experience import ExperienceStore
from agentic_rag_vlm.retrieval import HAARetriever

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "clip_reconstruction", ROOT / "reproducibility/iros2026/run_clip_retrieval.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def query():
    return SimpleNamespace(
        id="cup-query", name="cup-query", category="cup", superclass="container",
        affordance_type="GRASPABLE_BODY", material="ceramic", fragility=.4, region="body",
        rgb="query.png", sha256="fixture-sha", origin="new_render",
    )


def record(identifier, vector, **overrides):
    row = {
        "id": identifier, "category": "cup", "superclass": "container",
        "affordance_type": "GRASPABLE_BODY", "material": "ceramic",
        "fragility": .4, "region": "body", "outcome": 1,
        "visual_embedding": vector,
        "strategy": {"force_n": 20., "aperture_m": .05, "approach": "top", "synergy": "power"},
        "provenance": {"domain": "test", "source_episode": "fixture",
                       "evidence_kind": "test_fixture", "image_sha256": "fixture-sha"},
    }
    row.update(overrides)
    return row


def retriever(*rows):
    store = ExperienceStore(embedding_space="test_fixture", dimension=2, domain="test")
    for row in rows:
        store.add(row)
    return HAARetriever(store)


def test_fusion_scores_and_visual_baseline_are_logged_separately():
    retrieval = retriever(
        record("a", [1., 0.]),
        record("b", [0., 1.]),
        record("c", [1., 0.], outcome=0),
    )
    result = runner.evaluate_queries(retrieval, [vars(query())], [[1., 0.]])[0]
    haa = result["HAA-RAG"]
    assert haa["ranked_ids"] == ["a", "c", "b"]
    scores = {row["card_id"]: row for row in haa["rankings"]}
    assert scores["a"]["category_score"] == 1.
    assert scores["a"]["affordance_score"] == 1.
    assert scores["a"]["final_score"] == pytest.approx(1.)
    assert scores["b"]["final_score"] == pytest.approx(.6)
    assert scores["c"]["unpenalized_score"] == pytest.approx(1.)
    assert scores["c"]["final_score"] == pytest.approx(.7)
    baseline = result["CLIP-Only"]
    assert baseline["ranked_ids"] == ["a", "c", "b"]
    assert baseline["rankings"][1]["final_score"] == 1.
    assert baseline["stages"]["failure_penalty"] is False
    assert result["attribute_source"] == "provided_image_manifest"
    assert result["query_image"]["origin"] == "new_render"


def test_category_top_thirty_precedes_visual_sorting_and_ties_are_stable():
    rows = [record(f"{index:02d}", [0., 1.]) for index in range(31)]
    rows[-1]["visual_embedding"] = [1., 0.]
    ranked, stages = runner.visual_baseline(query(), np.array([1., 0.]), rows)
    assert stages["category_matches"] == 31
    assert stages["category_top30"] == 30
    assert [row["card_id"] for row in ranked] == ["00", "01", "02"]
    ranked_reversed, _ = runner.visual_baseline(query(), np.array([1., 0.]), list(reversed(rows)))
    assert ranked_reversed == ranked


def test_same_superclass_is_fuzzy_match_and_unrelated_records_are_discarded():
    rows = [
        record("exact", [0., 1.]),
        record("fuzzy", [1., 0.], category="mug"),
        record("unrelated", [1., 0.], category="tool", superclass="tool"),
    ]
    ranked, _ = runner.visual_baseline(query(), np.array([1., 0.]), rows)
    assert [row["card_id"] for row in ranked] == ["fuzzy", "exact"]
    assert ranked[0]["category_score"] == .5


def test_metrics_declare_relevance_and_stop_at_rank_three():
    rows = [record(str(index), [1., 0.], affordance_type="FRAGILE") for index in range(3)]
    rows.append(record("positive-at-four", [1., 0.]))
    result = runner.metrics(rows, "GRASPABLE_BODY")
    assert result["MRR@3"] == result["MRR"] == 0.
    result = runner.metrics([record("failure", [1., 0.], outcome=0),
                             record("success", [1., 0.])], "GRASPABLE_BODY")
    assert result["MRR@3"] == .5
    assert result["P@3"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("bad", ["nonfinite", "zero", "wrong_dimension", "wrong_count"])
def test_encoder_must_return_one_unit_768d_vector_per_image(bad):
    class Encoder:
        def encode(self, paths):
            values = np.zeros((len(paths), 768))
            values[:, 0] = 1.
            if bad == "nonfinite":
                values[0, 0] = np.nan
            elif bad == "zero":
                values[0] = 0.
            elif bad == "wrong_dimension":
                values = values[:, :64]
            else:
                values = values[:0]
            return values
    with pytest.raises(ValueError):
        runner.image_features(Encoder(), [Path("fixture.png")])


def test_batch_size_is_used_without_skipping_images():
    batches = []
    class Encoder:
        def encode(self, paths):
            batches.append(list(paths))
            result = np.zeros((len(paths), 768))
            result[:, 0] = 1.
            return result
    values = runner.image_features(Encoder(), list(range(5)), batch_size=2)
    assert values.shape == (5, 768)
    assert batches == [[0, 1], [2, 3], [4]]


def inputs(tmp_path):
    def image(name, color):
        path = tmp_path / name
        Image.new("RGB", (2, 2), color).save(path)
        return {"rgb": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "origin": "new_render"}
    shared_reference = image("reference.png", (255, 255, 255))
    bank = [{
        "exp_id": index, "object_name": f"cup-{index}", "category": "cup",
        "affordance_type": "GRASPABLE_BODY", "material": "ceramic", "fragility": .4,
        "graspable_region": "body", "grasp_type": "power", "success": True,
        "grasp_params": {"gripper_width": .05, "force": 20.},
    } for index in range(116)]
    refs = [{"exp_id": row["exp_id"], "superclass": "container", **shared_reference} for row in bank]
    queries = [{
        "id": f"query-{index}", "category": "cup", "superclass": "container",
        "affordance_type": "GRASPABLE_BODY", "material": "ceramic",
        "fragility": .4, "region": "body", **image(f"query-{index}.png", (index, 0, 0)),
    } for index in range(12)]
    return bank, {"reference_images": refs, "queries": queries}


def test_one_reference_can_describe_multiple_experiences(tmp_path):
    bank, manifest = inputs(tmp_path)
    _, _, bank_paths, query_paths = runner.validate_inputs(bank, manifest, tmp_path)
    assert len(bank_paths) == 116 and len(set(bank_paths)) == 1
    assert len(query_paths) == 12


@pytest.mark.parametrize("corrupt", ["duplicate_reference", "nan_fragility", "numeric_success", "query_overlap"])
def test_manifest_rejects_ambiguous_ids_and_invalid_labels(tmp_path, corrupt):
    bank, manifest = inputs(tmp_path)
    if corrupt == "duplicate_reference":
        manifest["reference_images"][1]["exp_id"] = 0
    elif corrupt == "nan_fragility":
        manifest["queries"][0]["fragility"] = float("nan")
    elif corrupt == "numeric_success":
        bank[0]["success"] = 1
    else:
        manifest["queries"][0].update({key: manifest["reference_images"][0][key] for key in ("rgb", "sha256")})
    with pytest.raises(ValueError):
        runner.validate_inputs(bank, manifest, tmp_path)


def test_check_inputs_never_loads_model(tmp_path, monkeypatch):
    bank, manifest = inputs(tmp_path)
    bank_path, manifest_path = tmp_path / "bank.json", tmp_path / "images.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    def reject_model(*args, **kwargs):
        raise AssertionError("Input validation must not initialize CLIP.")
    monkeypatch.setattr(runner, "CLIPVisualEncoder", reject_model)
    monkeypatch.setattr("sys.argv", [
        "run_clip_retrieval.py", "--historical-bank", str(bank_path),
        "--images", str(manifest_path), "--check-inputs",
    ])
    runner.main()


def test_missing_query_embedding_cannot_silently_drop_denominator():
    with pytest.raises(ValueError, match="Each query"):
        runner.evaluate_queries(retriever(record("a", [1., 0.])), [vars(query())], [])


def test_output_contains_input_provenance_and_encoder_identity(tmp_path, monkeypatch):
    bank, manifest = inputs(tmp_path)
    bank_path, manifest_path, output = tmp_path / "bank.json", tmp_path / "images.json", tmp_path / "result.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    class FixtureEncoder:
        model_id = "test_fixture_encoder"
        embedding_space = "test_fixture_space"
        def __init__(self, path, *, device):
            assert device == "cpu"
            self.processor = SimpleNamespace(to_dict=lambda: {"do_resize": True, "size": {"shortest_edge": 224}})
            self.model = SimpleNamespace(config=SimpleNamespace(to_dict=lambda: {
                "patch_size": 14, "hidden_size": 1024, "projection_dim": 768,
            }))
        def encode(self, paths):
            result = np.zeros((len(paths), 768))
            result[:, 0] = 1.
            return result
    monkeypatch.setattr(runner, "CLIPVisualEncoder", FixtureEncoder)
    monkeypatch.setattr("sys.argv", [
        "run_clip_retrieval.py", "--historical-bank", str(bank_path),
        "--images", str(manifest_path), "--output", str(output), "--batch-size", "5",
    ])
    runner.main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert len(result["reference_images"]) == 116 and len(result["queries"]) == 12
    assert result["encoder"]["model_id"] == "test_fixture_encoder"
    assert result["encoder"]["batch_size"] == 5
    assert result["metric_definitions"]["ranking_cutoff"] == 3
    assert "analytical" in result["protocol"]["experience_outcomes"]
    assert result["summary"]["HAA-RAG"]["MRR"] == result["summary"]["HAA-RAG"]["MRR@3"]
    assert result["queries"][0]["HAA-RAG"]["rankings"][0]["provenance"]["image_origin"] == "new_render"


    assert result["encoder"]["preprocessing"] == {"do_resize": True, "size": {"shortest_edge": 224}}
    assert result["encoder"]["model_config"]["projection_dim"] == 768
    references = {str(row["exp_id"]): row for row in result["reference_images"]}
    assert len(references) == 116
    for query_row in result["queries"]:
        query_vector = np.asarray(query_row["visual_embedding"])
        assert query_vector.shape == (768,)
        for ranked in query_row["CLIP-Only"]["rankings"]:
            reference_vector = np.asarray(references[ranked["card_id"]]["visual_embedding"])
            assert reference_vector.shape == (768,)
            cosine = query_vector @ reference_vector / (np.linalg.norm(query_vector) * np.linalg.norm(reference_vector))
            assert ranked["visual_score"] == pytest.approx(cosine)
