"""Post-execution checks for the four constraints in paper Sec. III-B.

An inferred constraint is a requirement. Satisfaction needs a measured execution
check with a source, or supported measurements in an execution receipt.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Mapping, Sequence


CONSTRAINTS = (
    "collision_avoidance",
    "content_preservation",
    "support_dependency",
    "occlusion_handling",
)


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _measured_bool(value):
    return value if type(value) is bool else None


def _within_upper_bound(value, maximum):
    return 0 <= value <= maximum if _finite_number(value) else None


def _measurement_check(name: str, compiled: Mapping[str, Any], feedback: Mapping[str, Any]):
    """Derive a check from explicit post-execution measurements when available."""
    measured = feedback.get("measurements", {})
    source = feedback.get("source")
    if not isinstance(measured, Mapping) or not isinstance(source, str) or not source.strip():
        return None
    if name == "collision_avoidance":
        height = measured.get("approach_height_delta_m")
        checks = [_measured_bool(measured.get("collision_free")),
                  _measured_bool(measured.get("away_from_fragile_neighbor")),
                  _within_upper_bound(measured.get("force_scale"), compiled.get("force_scale", .8)),
                  height >= compiled.get("approach_height_delta_m", .03) if _finite_number(height) else None]
    elif name == "content_preservation":
        direction = measured.get("approach_direction")
        vertical = None
        if (isinstance(direction, (list, tuple)) and len(direction) == 3
                and all(_finite_number(value) for value in direction)):
            vertical = all(abs(value - expected) <= 1e-6 for value, expected in zip(direction, (0., 0., -1.)))
        checks = [_measured_bool(measured.get("content_preserved")), vertical,
                  _within_upper_bound(measured.get("velocity_scale"), compiled.get("velocity_scale", .5))]
    elif name == "support_dependency":
        completed = measured.get("completed_targets_before_grasp")
        required = compiled.get("prerequisites", [])
        if (not required or not isinstance(completed, (list, tuple))
                or not all(isinstance(value, str) and value for value in completed)):
            return None
        checks = [set(required).issubset(completed)]
    else:
        approach = measured.get("approach")
        checks = [_measured_bool(measured.get("path_collision_free")),
                  approach == "lateral" if approach in ("top", "lateral") else None]
    if any(value is False for value in checks):
        satisfied = False
    elif all(value is True for value in checks):
        satisfied = True
    else:
        return None
    return {"satisfied": bool(satisfied), "source": source, "measurements": dict(measured)}


def evaluate_constraints(
    compiled_constraints: Mapping[str, Any] | Sequence[str],
    execution_feedback: Mapping[str, Any],
) -> dict[str, Any]:
    """Check one executed attempt, preserving unknown and no-active cases.

    ``constraint_checks`` can contain already evaluated post-execution checks
    ``{name: {satisfied: bool, source: str, ...}}``. Alternatively, ``source``
    plus ``measurements`` supplies observations consumed by this module.
    Planning fields such as ``path_validated`` do not establish execution.
    """
    compiled = compiled_constraints if isinstance(compiled_constraints, Mapping) else {}
    active = compiled.get("constraints", []) if isinstance(compiled_constraints, Mapping) else compiled_constraints
    if not isinstance(active, (list, tuple)) or any(name not in CONSTRAINTS for name in active):
        raise ValueError("Use the four documented constraint names.")
    if not isinstance(execution_feedback, Mapping):
        raise ValueError("Execution feedback must be a mapping.")
    active = list(dict.fromkeys(active))
    provided = execution_feedback.get("constraint_checks", {})
    if not isinstance(provided, Mapping):
        raise ValueError("constraint_checks must map names to execution checks.")
    checks = []
    for name in active:
        derived = _measurement_check(name, compiled, execution_feedback)
        record = provided.get(name)
        valid_record = (isinstance(record, Mapping) and type(record.get("satisfied")) is bool
                        and isinstance(record.get("source"), str) and bool(record["source"].strip()))
        # A directly observed violation takes precedence over a conflicting pass.
        if derived is not None and (not derived["satisfied"] or not valid_record):
            record, valid_record = derived, True
        if valid_record:
            checks.append({"constraint": name, "status": "satisfied" if record["satisfied"] else "failed",
                           "source": record["source"], "evidence": dict(record)})
        else:
            checks.append({"constraint": name, "status": "unverified", "source": None,
                           "reason": "missing_post_execution_measurement"})
    statuses = {row["status"] for row in checks}
    if not active:
        status = "not_applicable"
    elif "failed" in statuses:
        status = "failed"
    elif "unverified" in statuses:
        status = "unverified"
    else:
        status = "satisfied"
    return {"evidence_kind": "new_post_execution_constraint_evaluation", "status": status,
            "active_constraints": active, "checks": checks,
            "observation_id": execution_feedback.get("observation_id")}


def summarize_constraint_trials(trials: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Count trials once, including failed attempts and missing measurements.

    A trial passes when all active constraints on every executed attempt pass.
    A later successful retry cannot erase an earlier constraint violation.
    ``not_applicable`` trials are reported separately, never treated as passes.
    """
    counts = Counter({name: 0 for name in ("satisfied", "failed", "unverified", "not_applicable")})
    trial_rows = []
    active_trials = attempts_total = 0
    for attempts in trials:
        statuses = []
        active = False
        for attempt in attempts:
            status = attempt.get("status")
            if status not in counts:
                raise ValueError("Unknown per-attempt constraint status.")
            if bool(attempt.get("active_constraints")) == (status == "not_applicable"):
                raise ValueError("Active constraints and per-attempt status disagree.")
            statuses.append(status)
            active |= bool(attempt.get("active_constraints"))
        attempts_total += len(statuses)
        active_trials += int(active)
        if "failed" in statuses:
            status = "failed"
        elif not statuses or "unverified" in statuses:
            status = "unverified"
        elif active:
            status = "satisfied"
        else:
            status = "not_applicable"
        counts[status] += 1
        trial_rows.append({"status": status, "attempts": len(statuses), "active_constraints_observed": active})
    total = len(trial_rows)
    return {"trials": total, "attempts": attempts_total, "active_trials": active_trials,
            "counts": dict(counts), "trial_statuses": trial_rows,
            "satisfaction_rate_all_trials": counts["satisfied"] / total if total and active_trials else None,
            "satisfaction_rate_active_trials": counts["satisfied"] / active_trials if active_trials else None,
            "verified_active_trials": counts["satisfied"] + counts["failed"],
            "definition": "all active constraints on every attempt; unknown remains unverified; no-active is separate"}
