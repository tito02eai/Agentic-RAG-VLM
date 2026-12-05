"""Paper task definitions and public-observation bindings for later validation.

The catalogue is transcribed from the manuscript. Object positions, camera
parameters, sorting objects and destinations are supplied by the caller.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from agentic_rag_vlm.runtime import Subgoal, TaskSpec
from agentic_rag_vlm.scene import RELATIONS
from scripts.agentic_framework import PublicObject


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "paper_protocol.json"


@dataclass(frozen=True)
class PaperTaskPlan:
    task: TaskSpec
    protocol: dict
    execution_requirements: dict

    def to_dict(self) -> dict:
        return {
            "task": asdict(self.task),
            "protocol": deepcopy(self.protocol),
            "execution_requirements": deepcopy(self.execution_requirements),
        }


def load_protocol() -> dict:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    tasks = protocol["tasks"]
    if len({task["id"] for task in tasks}) != 12 or len(protocol["objects"]) != 12:
        raise ValueError("The paper catalogue requires 12 tasks and 12 Table I objects.")
    if {group: sum(task["group"] == group for task in tasks)
            for group in ("SG", "IT", "LH")} != {"SG": 6, "IT": 4, "LH": 2}:
        raise ValueError("Paper task groups must contain 6 SG, 4 IT and 2 LH tasks.")
    return protocol


def task_requirements(task_id: str) -> dict:
    protocol = load_protocol()
    tasks = {task["id"]: task for task in protocol["tasks"]}
    if task_id not in tasks:
        raise ValueError(f"Unknown paper task: {task_id}")
    return {**deepcopy(tasks[task_id]), **deepcopy(protocol["task_requirements"][task_id])}


def _category(value: str) -> str:
    return value.casefold().strip().replace(" ", "_").replace("-", "_")


def validate_task_scene(
    task_id: str,
    objects: Mapping[str, PublicObject],
    bindings: Mapping[str, str],
    *,
    relations: Sequence[Mapping] = (),
) -> dict:
    """Check supplied scene identities and relation witnesses for a paper task.

    The caller binds identified public objects to manuscript object roles.
    Metric locations and perceived attributes are retained as observations.
    """
    protocol = load_protocol()
    requirements = task_requirements(task_id)
    catalogue = {item["id"]: item for item in protocol["objects"]}
    extra = protocol["object_catalogue_notes"]["additional_task_roles"]
    roles = {**catalogue, **extra}
    if not isinstance(objects, Mapping) or not objects or not isinstance(bindings, Mapping):
        raise ValueError("Provide visible public objects and explicit object-role bindings.")
    for identity, obj in objects.items():
        if not isinstance(obj, PublicObject):
            raise ValueError("Task scene entries must be public observed objects.")
        if not isinstance(identity, str) or not identity or obj.name != identity:
            raise ValueError("Each public-object key must equal its nonempty observed name.")
        if len(obj.center_xyz_m) != 3 or not all(math.isfinite(v) for v in obj.center_xyz_m):
            raise ValueError("Public object positions must be finite 3D observations.")
        if not isinstance(obj.category, str) or not obj.category.strip():
            raise ValueError("Public objects need an observed category.")
        if not math.isfinite(obj.fragility) or not 0 <= obj.fragility <= 1:
            raise ValueError("Observed fragility must be finite and in [0, 1].")
    if any(role not in roles for role in bindings):
        raise ValueError("An object binding names an unknown paper role.")
    if any(not isinstance(identity, str) or identity not in objects for identity in bindings.values()):
        raise ValueError("Every bound role must refer to a visible public object.")
    if len(set(bindings.values())) != len(bindings):
        raise ValueError("Distinct paper object roles require distinct observed identities.")
    if set(requirements["required_roles"]) - set(bindings):
        raise ValueError(f"Missing paper object roles: {requirements['required_roles']}")

    observed = {}
    for role, identity in bindings.items():
        obj, reference = objects[identity], roles[role]
        accepted = {_category(value) for value in [role, *reference["category_aliases"]]}
        if _category(obj.category) not in accepted:
            raise ValueError(f"Observed category for {identity} does not match paper role {role}.")
        observed[role] = {
            "observed_id": identity,
            "category": obj.category,
            "material": obj.material,
            "fragility": obj.fragility,
            "affordance_type": obj.affordance_type,
            "center_xyz_m": list(obj.center_xyz_m),
            "reference": deepcopy(reference),
        }

    witnesses = []
    for relation in relations:
        edge = dict(relation)
        if (edge.get("source") not in objects or edge.get("target") not in objects
                or edge.get("source") == edge.get("target")
                or edge.get("relation") not in RELATIONS):
            raise ValueError("Scene relations need distinct visible endpoints and a supported relation.")
        witnesses.append(edge)
    bound_options = [
        {**option, "source": bindings[option["source"]], "target": bindings[option["target"]]}
        for option in requirements.get("relation_options", [])
    ]
    if bound_options and not any(
        all(edge.get(key) == option[key] for key in ("source", "target", "relation"))
        for edge in witnesses for option in bound_options
    ):
        raise ValueError("The observation needs the paper task's neighbor or occlusion relation.")
    matched = [
        edge for edge in witnesses
        if any(all(edge.get(key) == option[key] for key in ("source", "target", "relation"))
               for option in bound_options)
    ]
    scene_kind = requirements.get("scene_kind")
    expected_ids = {bindings[role] for role in requirements["required_roles"]}
    if scene_kind in {"uncluttered_single_target", "three_object_clearing"} and set(objects) != expected_ids:
        raise ValueError("The declared scene contains objects outside this paper task's object set.")
    return {
        "task_id": task_id,
        "group": requirements["group"],
        "bindings": dict(bindings),
        "observed_objects": observed,
        "relation_witnesses": witnesses,
        "required_relation_options": bound_options,
        "matched_required_relations": matched,
        "identity_source": "caller bindings of observed public object identities",
        "catalogue_source": "manuscript Table I and Sec. V-A",
    }


def build_paper_task(
    task_id: str,
    objects: Mapping[str, PublicObject],
    bindings: Mapping[str, str],
    destinations: Mapping[str, str],
    *,
    sorting_targets: Sequence[str] | None = None,
    sort_order: str | None = None,
    relations: Sequence[Mapping] = (),
) -> PaperTaskPlan:
    """Build the shared runtime TaskSpec with explicit execution requirements.

    Destinations are caller-verified labels for the executor. For sorting,
    the caller supplies three Table I identities and their destination map.
    """
    requirements = task_requirements(task_id)
    scene = validate_task_scene(task_id, objects, bindings, relations=relations)
    if not isinstance(destinations, Mapping):
        raise ValueError("Provide a verified destination mapping.")
    choices = []
    if requirements.get("requires_declared_sorting_targets"):
        if (not isinstance(sorting_targets, (list, tuple)) or len(sorting_targets) != 3
                or not all(isinstance(name, str) for name in sorting_targets)
                or len(set(sorting_targets)) != 3):
            raise ValueError("Declare three distinct observed identities for fragility sorting.")
        known_ids = {identity for role, identity in bindings.items() if role != "occluding_box"}
        if not set(sorting_targets) <= known_ids:
            raise ValueError("Sorting targets must be visible identities bound to Table I objects.")
        if sort_order not in {"ascending", "descending"}:
            raise ValueError("Declare ascending or descending fragility order.")
        targets = sorted(sorting_targets, key=lambda name: objects[name].fragility,
                         reverse=sort_order == "descending")
        choices.append({
            "sorting_target_ids": list(sorting_targets),
            "sort_order": sort_order,
            "fragility_source": "observed public attributes",
            "tie_order": "caller-declared target order",
            "destination_semantics": "caller-declared object-to-destination mapping",
        })
    else:
        if sorting_targets is not None or sort_order is not None:
            raise ValueError("Sorting declarations apply only to LH_sort_fragility.")
        targets = [bindings[role] for role in requirements["target_roles"]]
    if any(
        not isinstance(destinations.get(name), str) or not destinations[name].strip() for name in targets
    ):
        raise ValueError("Provide a verified destination label for every task target.")
    protected = tuple(bindings[role] for role in requirements["protected_roles"])
    task = TaskSpec(
        task_id=task_id,
        instruction=requirements["instruction"],
        subgoals=tuple(Subgoal(name, destinations[name]) for name in targets),
        protected_objects=protected,
        reorderable=bool(requirements.get("reorderable", False)),
    )
    pairs = []
    for edge in scene["relation_witnesses"]:
        if edge["relation"] == "supports":
            pair = {"before": edge["target"], "after": edge["source"]}
        elif edge["relation"] == "on_top_of":
            pair = {"before": edge["source"], "after": edge["target"]}
        else:
            continue
        if pair["after"] in targets and pair not in pairs:
            pairs.append(pair)
    occlusion = requirements.get("occlusion_resolution")
    execution = {
        "required_approach": requirements.get("required_approach"),
        "protected_object_ids": list(protected),
        "required_scene_relations": scene["matched_required_relations"],
        "prerequisite_pairs": pairs,
        "occlusion_resolution": {
            "target": bindings[occlusion["target_role"]],
            "occluder": bindings[occlusion["occluder_role"]],
        } if occlusion else None,
    }
    metadata = {
        **scene,
        "implementation_date": "2026-12-06",
        "implementation_choices": choices,
        "execution_requirements": deepcopy(execution),
        "destination_source": "caller-supplied verified executor labels",
        "paper_unspecified": load_protocol()["reconstruction"]["unspecified_by_manuscript"],
    }
    return PaperTaskPlan(task, metadata, execution)
