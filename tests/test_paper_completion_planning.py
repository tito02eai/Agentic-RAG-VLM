"""Small injected-client fixtures; no inference, simulation or benchmark runs."""
from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from agentic_rag_vlm.experience import ExperienceStore
from agentic_rag_vlm.observation import PlanningObservation
from agentic_rag_vlm.pipeline import PipelineConfig
from agentic_rag_vlm.qwen_adapter import VLMResult
from scripts.agentic_framework import PublicObject
from reproducibility.iros2026.paper_completion.planning import (
    PROFILES, ObservedGeometryHeuristicPipeline, QwenOnlyPipeline,
    bind_observation, make_pipeline, normalize_profile,
)


SPACE = "openai/clip-vit-large-patch14@sha256:" + "1"*64


class StubClient:
    def __init__(self, parsed=None, *, response_model="Qwen/Qwen3-VL-8B-Instruct"):
        self.parsed = parsed or {"decision": "execute", "summary": "injected unit fixture"}
        self.response_model = response_model
        self.requests = []

    def infer(self, images, prompt):
        self.requests.append((images, prompt))
        return VLMResult(self.parsed, json.dumps(self.parsed), 0.,
                         "Qwen/Qwen3-VL-8B-Instruct", self.response_model, {})


def store():
    result = ExperienceStore(embedding_space=SPACE, domain="unit_fixture_not_experiment")
    result.add({"id": "fixture", "category": "cup", "superclass": "container",
                "affordance_type": "handle", "material": "ceramic", "fragility": .3,
                "region": "handle", "strategy": {"synergy": "power", "force_n": 25.,
                "aperture_m": .06, "approach": "top"}, "outcome": 1,
                "visual_embedding": [1.]+[0.]*767,
                "provenance": {"domain": result.domain, "source_episode": "fixture_only",
                               "evidence_kind": "unit_fixture", "image_sha256": "0"*64}})
    return result


@pytest.fixture
def observation(tmp_path):
    image = tmp_path/"fixture.png"
    Image.new("RGB", (4, 3), "white").save(image)
    cup = PublicObject("cup", (.5, .2, .8), "cup", "container", "handle", "ceramic", .3, "handle", 1.)
    return PlanningObservation({"cup": cup}, {"cup": [1.]+[0.]*767}, SPACE, "fixture-observation",
                               {"observed_geometry": {"cup": {"half_extents_m": [.03, .04, .05]}}}, (image,))


def grounding():
    return SimpleNamespace(depth_m=np.full((3, 4), .2),
                           intrinsics=np.array([[10., 0., 1.], [0., 10., 1.], [0., 0., 1.]]),
                           camera_to_world=np.array([[1., 0., 0., .45], [0., -1., 0., 0.],
                                                     [0., 0., -1., .825], [0., 0., 0., 1.]]),
                           evaluator={"truth_position": [100., 100., 100.]})


def action_reply(**changes):
    action = {"target": "cup", "contact_pixel_xy": [1, 1], "approach_direction": [0, 0, -1],
              "gripper_width_m": .06, "force_n": 30., "grasp_type": "power"}
    return {**action, **changes}


@pytest.mark.parametrize("alias,canonical", [("full", "Full"), ("vlm_only", "VLM-Only"),
    ("no_memory", "w/o Episodic Memory"), ("no_rag", "w/o HAA-RAG"),
    ("w/o Reflection", "w/o Recovery"), ("no_scene_graph", "w/o Scene Graph")])
def test_profile_normalization(alias, canonical):
    assert normalize_profile(alias) == canonical
    assert canonical in PROFILES


@pytest.mark.parametrize("profile,disabled", [("Full", None), ("w/o Recovery", "recovery_enabled"),
    ("w/o Episodic Memory", "memory_enabled"), ("w/o Scene Graph", "scene_graph_enabled"),
    ("w/o HAA-RAG", "rag_enabled")])
def test_each_ablation_changes_one_module_only(profile, disabled):
    pipeline = make_pipeline(profile, store=store(), client=StubClient())
    expected = asdict(PipelineConfig())
    if disabled:
        expected[disabled] = False
    assert asdict(pipeline.config) == expected
    assert pipeline.reasoner is not None
    assert pipeline.retriever is not None


def test_full_requires_store_and_client_and_does_not_load_synthetic_defaults():
    with pytest.raises(ValueError, match="ExperienceStore"):
        make_pipeline("Full", client=StubClient())
    with pytest.raises(ValueError, match="client"):
        make_pipeline("Full", store=store())
    wrong = ExperienceStore(embedding_space="synthetic", dimension=4, domain="unit_fixture")
    with pytest.raises(ValueError, match="768"):
        make_pipeline("Full", store=wrong, client=StubClient())
    empty = ExperienceStore(embedding_space=SPACE, domain="unit_fixture")
    with pytest.raises(ValueError, match="outcome-labelled"):
        make_pipeline("Full", store=empty, client=StubClient())


def test_full_reviews_task_and_current_images_and_retains_exact_raw_reply(observation):
    client = StubClient()
    pipeline = make_pipeline("Full", store=store(), client=client)
    bind_observation(pipeline, observation, "Put observed cup into caller destination")
    action, evidence = pipeline.plan(observation.objects["cup"], observation.objects)
    pipeline.reasoner.think(action, evidence, [], 0)
    assert action.position_xyz_m == (.5, .2, .8)
    assert "Put observed cup into caller destination" in client.requests[0][1]
    assert pipeline.model_calls[0]["raw_text"] == json.dumps(client.parsed)
    assert pipeline.model_calls[0]["images"][0]["sha256"] == hashlib.sha256(observation.images[0].read_bytes()).hexdigest()
    assert pipeline.model_calls is pipeline.audit_client.calls


def test_bind_rejects_mixed_encoder_and_unbound_objects(observation):
    pipeline = make_pipeline("Full", store=store(), client=StubClient())
    with pytest.raises(ValueError, match="bind"):
        pipeline.plan(observation.objects["cup"], observation.objects)
    with pytest.raises(ValueError, match="encoder"):
        bind_observation(pipeline, replace(observation, embedding_space="wrong"), "task")
    with pytest.raises(ValueError, match="768"):
        bind_observation(pipeline, replace(observation, visual_embeddings={}), "task")
    bind_observation(pipeline, observation, "task")
    changed = {"cup": replace(observation.objects["cup"], center_xyz_m=(100., 100., 100.))}
    with pytest.raises(ValueError, match="currently bound"):
        pipeline.plan(changed["cup"], changed)


@pytest.mark.parametrize("profile", ["Full", "w/o Scene Graph"])
def test_side_is_task_requirement_even_without_scene_graph(observation, profile):
    pipeline = make_pipeline(profile, store=store(), client=StubClient())
    pipeline.paper_requirements = {"required_approach": "side"}
    bind_observation(pipeline, observation, "side grasp")
    with pytest.raises(ValueError, match="observed"):
        pipeline.plan(observation.objects["cup"], observation.objects)
    context = {**observation.scene_context, "grasp_approach_directions": {"cup": [1., 0., 0.]},
               "grasp_approach_direction_sources": {"cup": "unit fixture observed plane normal"}}
    bind_observation(pipeline, replace(observation, scene_context=context), "side grasp")
    action, evidence = pipeline.plan(observation.objects["cup"], observation.objects)
    assert action.strategy["approach"] == "lateral"
    assert action.strategy["approach_direction_world"] == [1., 0., 0.]
    assert evidence["implementation_choices"][0]["historical_reconstruction"] is False
    assert evidence["implementation_choices"][0]["horizontal_z_tolerance"] == 1e-6


def test_observed_side_direction_requires_provenance_and_strict_horizontal_tolerance(observation):
    pipeline = make_pipeline("Full", store=store(), client=StubClient())
    pipeline.paper_requirements = {"required_approach": "side"}
    context = {**observation.scene_context, "grasp_approach_directions": {"cup": [1., 0., 0.]}}
    bind_observation(pipeline, replace(observation, scene_context=context), "side grasp")
    with pytest.raises(ValueError, match="source"):
        pipeline.plan(observation.objects["cup"], observation.objects)
    context["grasp_approach_direction_sources"] = {"cup": "unit fixture observed plane normal"}
    context["grasp_approach_directions"]["cup"] = [float(np.sqrt(1.-.001**2)), 0., .001]
    bind_observation(pipeline, replace(observation, scene_context=context), "side grasp")
    with pytest.raises(ValueError, match="horizontal"):
        pipeline.plan(observation.objects["cup"], observation.objects)


def test_qwen_only_grounds_prediction_in_depth_not_public_center_or_truth(observation):
    pipeline = make_pipeline("vlm_only", client=StubClient(action_reply()))
    assert isinstance(pipeline, QwenOnlyPipeline)
    bind_observation(pipeline, observation, "pick the visible cup", grounding=grounding())
    assert not hasattr(pipeline.grounding, "evaluator")
    action, evidence = pipeline.plan(observation.objects["cup"], observation.objects)
    assert action.position_xyz_m == pytest.approx([.45, 0., .625])
    assert "center_xyz" not in pipeline.model_calls[0]["prompt"]
    assert evidence["grounding"]["sampled_depth_pixel_xy"] == [1, 1]
    assert pipeline.retriever is None and pipeline.reasoner is None
    assert not any(asdict(pipeline.config)[k] for k in (
        "rag_enabled", "scene_graph_enabled", "memory_enabled", "recovery_enabled"))


def test_qwen_only_depth_must_match_first_rgb_image_size_without_model_call(observation):
    client = StubClient(action_reply())
    pipeline = make_pipeline("VLM-Only", client=client)
    wrong = grounding()
    wrong.depth_m = np.full((4, 3), .2)
    with pytest.raises(ValueError, match="match the first current RGB image size"):
        bind_observation(pipeline, observation, "pick cup", grounding=wrong)
    assert client.requests == []
    assert pipeline.model_calls == []
    assert pipeline.bound_observation is None


@pytest.mark.parametrize("change", [{"target": "other"}, {"contact_pixel_xy": [99, 99]},
    {"approach_direction": [0, 0, -10]}, {"force_n": -1}, {"gripper_width_m": .5}])
def test_qwen_only_invalid_model_reply_cannot_fallback(observation, change):
    pipeline = make_pipeline("VLM-Only", client=StubClient(action_reply(**change)))
    bind_observation(pipeline, observation, "pick cup", grounding=grounding())
    with pytest.raises(ValueError):
        pipeline.plan(observation.objects["cup"], observation.objects)
    assert len(pipeline.model_calls) == 1


def test_qwen_only_model_identity_and_metric_depth_are_required(observation):
    client = StubClient(action_reply(), response_model="some-other-model")
    pipeline = make_pipeline("VLM-Only", client=client)
    bind_observation(pipeline, observation, "pick cup")
    with pytest.raises(ValueError, match="metric depth"):
        pipeline.plan(observation.objects["cup"], observation.objects)
    assert client.requests == []
    bind_observation(pipeline, observation, "pick cup", grounding=grounding())
    with pytest.raises(ValueError, match="Qwen3-VL-8B"):
        pipeline.plan(observation.objects["cup"], observation.objects)
    assert pipeline.model_calls[0]["raw_text"] == json.dumps(action_reply())
    assert "error" in pipeline.model_calls[0]


@pytest.mark.parametrize("bad_field", ["parsed", "usage", "latency_ms"])
def test_malformed_response_preserves_serializable_raw_audit_and_never_executes(observation, bad_field):
    class MalformedClient:
        def infer(self, images, prompt):
            values = {"parsed": action_reply(), "raw_text": "original raw malformed response",
                      "latency_ms": 0., "requested_model": "Qwen3-VL-8B",
                      "response_model": "Qwen3-VL-8B", "usage": {}}
            values[bad_field] = {"invalid": object()} if bad_field == "usage" else float("nan")
            return VLMResult(**values)
    pipeline = make_pipeline("VLM-Only", client=MalformedClient())
    bind_observation(pipeline, observation, "pick cup", grounding=grounding())
    with pytest.raises(ValueError, match="non-finite or unsupported"):
        pipeline.plan(observation.objects["cup"], observation.objects)
    serialized = json.dumps(pipeline.model_calls, allow_nan=False)
    assert "original raw malformed response" in serialized
    assert pipeline.model_calls[0]["parsed"] is None
    assert "parse_error" in pipeline.model_calls[0]


@pytest.mark.parametrize("direction,approach", [([0., 0., -1.], "top"),
    ([1., 0., 0.], "lateral"), ([.6, 0., -.8], "custom")])
def test_qwen_direction_classification_preserves_oblique_actions(observation, direction, approach):
    pipeline = make_pipeline("VLM-Only", client=StubClient(action_reply(approach_direction=direction)))
    bind_observation(pipeline, observation, "pick cup", grounding=grounding())
    action, evidence = pipeline.plan(observation.objects["cup"], observation.objects)
    assert action.strategy["approach"] == approach
    assert action.strategy["approach_direction_world"] == direction
    assert evidence["implementation_choices"][0]["horizontal_z_tolerance"] == 1e-6


def test_qwen_required_side_rejects_small_nonhorizontal_direction(observation):
    direction = [float(np.sqrt(1.-.001**2)), 0., .001]
    pipeline = make_pipeline("VLM-Only", client=StubClient(action_reply(approach_direction=direction)))
    pipeline.paper_requirements = {"required_approach": "side"}
    bind_observation(pipeline, observation, "side grasp", grounding=grounding())
    with pytest.raises(ValueError, match="horizontal side"):
        pipeline.plan(observation.objects["cup"], observation.objects)


@pytest.mark.parametrize("size,fragility,flags,width,force,kind", [
    ([.005, .01, .02], .1, {}, .02, 45., "pinch"),
    ([.03, .04, .05], .8, {}, .072, 25., "side"),
    ([.05, .04, .1], .1, {"is_deformable": True}, .08, 30., "power"),
    ([.03, .04, .05], .1, {"is_fragile": True}, .072, 25., "side"),
])
def test_heuristic_uses_historical_formulas_on_observed_geometry(observation, size, fragility, flags, width, force, kind):
    objects = {"cup": replace(observation.objects["cup"], fragility=fragility)}
    context = {"observed_geometry": {"cup": {"half_extents_m": size, **flags}}}
    observed = replace(observation, objects=objects, scene_context=context)
    pipeline = make_pipeline("Heuristic")
    assert isinstance(pipeline, ObservedGeometryHeuristicPipeline)
    bind_observation(pipeline, observed, "pick cup")
    action, evidence = pipeline.plan(objects["cup"], objects)
    assert action.strategy["aperture_m"] == pytest.approx(width)
    assert action.strategy["force_n"] == force
    assert action.strategy["synergy"] == kind
    assert action.strategy["approach_direction_world"] == [0., 0., -1.]
    assert not evidence["implementation_choices"][0]["historical_reconstruction"]
    assert pipeline.model_calls == []


def test_heuristic_never_substitutes_paper_or_truth_size(observation):
    pipeline = make_pipeline("Heuristic")
    bind_observation(pipeline, replace(observation, scene_context={}), "pick cup")
    with pytest.raises(ValueError, match="observed_geometry"):
        pipeline.plan(observation.objects["cup"], observation.objects)
