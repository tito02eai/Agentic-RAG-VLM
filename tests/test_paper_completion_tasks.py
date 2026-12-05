"""Unit fixtures for manuscript task semantics; no benchmark cases are generated."""

from dataclasses import replace
import math

import pytest

from reproducibility.iros2026.paper_completion.tasks import (
    build_paper_task,
    load_protocol,
    task_requirements,
    validate_task_scene,
)
from scripts.agentic_framework import PublicObject


def observed(name, category, *, fragility=.3, material="ceramic", position=(.4, 0., .7)):
    return PublicObject(name, position, category, "fixture", "graspable_body",
                        material, fragility, "body", 1.)


def clearing_scene():
    objects = {
        "c": observed("c", "cup"),
        "a": observed("a", "fruit", fragility=.1, material="organic"),
        "w": observed("w", "cube", fragility=0., material="wood"),
    }
    bindings = {"ceramic_cup": "c", "apple": "a", "wood_cube": "w"}
    destinations = {name: f"clear_{name}" for name in objects}
    return objects, bindings, destinations


def test_catalogue_preserves_paper_dimensions_and_attributes():
    protocol = load_protocol()
    objects = {row["id"]: row for row in protocol["objects"]}
    assert len(objects) == 12
    assert objects["banana"]["affordance_type"] == "wrappable"
    assert objects["ceramic_cup"]["fragility"] == .3
    assert objects["ceramic_bowl"]["fragility"] == .3
    assert objects["apple"]["dimensions_cm"] == {"diameter": 8}
    assert objects["smartphone"]["dimensions_cm"] == {"axes": [7, 1, 15]}
    assert objects["wine_glass"]["fragility"] == .9
    assert {g: sum(t["group"] == g for t in protocol["tasks"])
            for g in ("SG", "IT", "LH")} == {"SG": 6, "IT": 4, "LH": 2}
    assert task_requirements("IT_screwdriver_side")["historical"] is None


@pytest.mark.parametrize("task_id,role,category", [
    ("SG_cup", "ceramic_cup", "cup"),
    ("SG_apple", "apple", "fruit"),
    ("SG_bottle", "plastic_bottle", "bottle"),
    ("SG_banana", "banana", "banana"),
    ("SG_bowl", "ceramic_bowl", "bowl"),
    ("SG_cube", "wood_cube", "cube"),
])
def test_single_grasp_targets_are_bound_public_identities(task_id, role, category):
    plan = build_paper_task(task_id, {"visible": observed("visible", category)},
                            {role: "visible"}, {"visible": "caller_zone"})
    assert plan.task.subgoals[0].target == "visible"
    assert plan.task.subgoals[0].destination == "caller_zone"
    assert plan.protocol["observed_objects"][role]["center_xyz_m"] == [.4, 0., .7]
    assert not plan.task.reorderable


def test_wrong_category_and_extra_single_grasp_clutter_are_rejected():
    with pytest.raises(ValueError, match="category"):
        build_paper_task("SG_cup", {"v": observed("v", "vase")},
                         {"ceramic_cup": "v"}, {"v": "zone"})
    with pytest.raises(ValueError, match="outside"):
        build_paper_task("SG_cup", {"c": observed("c", "cup"), "v": observed("v", "vase")},
                         {"ceramic_cup": "c"}, {"c": "zone"})


def test_phone_task_requires_wine_glass_and_an_observed_adjacency():
    objects = {"phone": observed("phone", "electronics", fragility=.5),
               "glass": observed("glass", "wine_glass", fragility=.9)}
    bindings = {"smartphone": "phone", "wine_glass": "glass"}
    with pytest.raises(ValueError, match="neighbor"):
        build_paper_task("IT_phone_near_wine_glass", objects, bindings, {"phone": "zone"})
    relation = {"source": "glass", "target": "phone", "relation": "adjacent_to"}
    plan = build_paper_task("IT_phone_near_wine_glass", objects, bindings,
                            {"phone": "zone"}, relations=[relation])
    assert plan.task.protected_objects == ("glass",)
    assert plan.execution_requirements["required_scene_relations"] == [relation]
    wrong = {**objects, "glass": observed("glass", "vase")}
    with pytest.raises(ValueError, match="category"):
        build_paper_task("IT_phone_near_wine_glass", wrong, bindings, {"phone": "zone"},
                         relations=[relation])


def test_cup_task_protects_bound_vase():
    objects = {"cup": observed("cup", "mug"), "vase": observed("vase", "vase")}
    edge = {"source": "cup", "target": "vase", "relation": "adjacent_to"}
    plan = build_paper_task("IT_cup_near_vase", objects,
                            {"ceramic_cup": "cup", "glass_vase": "vase"},
                            {"cup": "zone"}, relations=[edge])
    assert plan.execution_requirements["protected_object_ids"] == ["vase"]


def test_ball_task_exposes_occluder_without_inventing_a_box_move():
    objects = {"ball": observed("ball", "sphere"), "box": observed("box", "box")}
    edge = {"source": "box", "target": "ball", "relation": "occludes"}
    plan = build_paper_task("IT_ball_behind_box", objects,
                            {"tennis_ball": "ball", "occluding_box": "box"},
                            {"ball": "zone"}, relations=[edge])
    assert [goal.target for goal in plan.task.subgoals] == ["ball"]
    assert plan.execution_requirements["occlusion_resolution"] == {"target": "ball", "occluder": "box"}
    assert plan.protocol["observed_objects"]["occluding_box"]["reference"].get("dimensions_cm") is None


def test_screwdriver_exposes_execution_approach_requirement():
    plan = build_paper_task("IT_screwdriver_side", {"tool": observed("tool", "tool")},
                            {"screwdriver": "tool"}, {"tool": "zone"})
    assert plan.execution_requirements["required_approach"] == "side"


def test_clearing_uses_paper_objects_and_public_support_prerequisite():
    objects, bindings, destinations = clearing_scene()
    edge = {"source": "c", "target": "a", "relation": "on_top_of"}
    plan = build_paper_task("LH_clear_table", objects, bindings, destinations, relations=[edge])
    assert [goal.target for goal in plan.task.subgoals] == ["c", "a", "w"]
    assert plan.task.reorderable
    assert plan.execution_requirements["prerequisite_pairs"] == [{"before": "c", "after": "a"}]
    with pytest.raises(ValueError, match="Missing"):
        build_paper_task("LH_clear_table", objects, {"ceramic_cup": "c", "wood_cube": "w"},
                         destinations)


@pytest.mark.parametrize("targets,order", [
    (None, "ascending"), (["c", "a"], "ascending"),
    (["c", "a", "w"], None), (["c", "a", "c"], "descending"),
])
def test_sorting_requires_explicit_three_objects_and_direction(targets, order):
    objects, bindings, destinations = clearing_scene()
    with pytest.raises(ValueError):
        build_paper_task("LH_sort_fragility", objects, bindings, destinations,
                         sorting_targets=targets, sort_order=order)


def test_sorting_uses_observed_fragility_and_declared_destinations():
    objects, bindings, destinations = clearing_scene()
    plan = build_paper_task("LH_sort_fragility", objects, bindings, destinations,
                            sorting_targets=["c", "a", "w"], sort_order="ascending")
    assert [goal.target for goal in plan.task.subgoals] == ["w", "a", "c"]
    assert plan.protocol["implementation_choices"][0]["fragility_source"] == "observed public attributes"
    assert not plan.task.reorderable
    descending = build_paper_task("LH_sort_fragility", objects, bindings, destinations,
                                  sorting_targets=["c", "a", "w"], sort_order="descending")
    assert [goal.target for goal in descending.task.subgoals] == ["c", "a", "w"]
    shared_bin = build_paper_task("LH_sort_fragility", objects, bindings,
                                  {name: "declared_bin" for name in objects},
                                  sorting_targets=["c", "a", "w"], sort_order="ascending")
    assert [goal.target for goal in shared_bin.task.subgoals] == ["w", "a", "c"]
    with pytest.raises(ValueError, match="destination label"):
        build_paper_task("LH_sort_fragility", objects, bindings, {"c": "one"},
                         sorting_targets=["c", "a", "w"], sort_order="ascending")


def test_sorting_ties_keep_declared_order_and_unknown_targets_are_rejected():
    objects, bindings, destinations = clearing_scene()
    objects = {name: replace(obj, fragility=.2) for name, obj in objects.items()}
    plan = build_paper_task("LH_sort_fragility", objects, bindings, destinations,
                            sorting_targets=["a", "c", "w"], sort_order="ascending")
    assert [goal.target for goal in plan.task.subgoals] == ["a", "c", "w"]
    with pytest.raises(ValueError, match="bound"):
        build_paper_task("LH_sort_fragility", objects, bindings, destinations,
                         sorting_targets=["a", "c", "unknown"], sort_order="ascending")


def test_observed_attributes_are_retained_alongside_paper_reference():
    item = observed("cup", "cup", fragility=.45, material="estimated_material")
    plan = build_paper_task("SG_cup", {"cup": item}, {"ceramic_cup": "cup"}, {"cup": "zone"})
    entry = plan.protocol["observed_objects"]["ceramic_cup"]
    assert entry["fragility"] == .45
    assert entry["material"] == "estimated_material"
    assert entry["reference"]["fragility"] == .3


def test_bad_public_geometry_binding_and_relation_endpoints_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        validate_task_scene("SG_cup", {"cup": observed("cup", "cup", position=(math.nan, 0., .7))},
                            {"ceramic_cup": "cup"})
    objects, bindings, destinations = clearing_scene()
    with pytest.raises(ValueError, match="distinct"):
        build_paper_task("LH_clear_table", objects,
                         {"ceramic_cup": "c", "apple": "c", "wood_cube": "w"}, destinations)
    with pytest.raises(ValueError, match="visible endpoints"):
        build_paper_task("LH_clear_table", objects, bindings, destinations,
                         relations=[{"source": "unknown", "target": "c", "relation": "supports"}])


def test_invalid_destination_mapping_and_unknown_task_are_rejected():
    with pytest.raises(ValueError, match="mapping"):
        build_paper_task("SG_cup", {"cup": observed("cup", "cup")}, {"ceramic_cup": "cup"}, None)
    with pytest.raises(ValueError, match="Unknown"):
        task_requirements("historical_fruit_task")
