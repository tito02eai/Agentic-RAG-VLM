"""Small contract fixtures for future instrumentation; no experiment results."""

import math

import pytest

from reproducibility.iros2026.paper_completion.metrics import (
    evaluate_constraints,
    summarize_constraint_trials,
)
from reproducibility.iros2026.paper_completion.timing import PhaseTimer, summarize_timings


def explicit(name, satisfied=True):
    return {"constraint_checks": {name: {"satisfied": satisfied, "source": "test_fixture:receipt_1"}}}


def test_nonempty_inference_without_execution_is_unverified():
    compiled = {"constraints": ["collision_avoidance"], "path_validated": True}
    result = evaluate_constraints(compiled, {"success": True})
    assert result["status"] == "unverified"
    assert result["checks"][0]["reason"] == "missing_post_execution_measurement"


def test_no_active_constraints_is_not_a_measured_pass():
    for compiled in ({}, {"constraints": []}, []):
        result = evaluate_constraints(compiled, {})
        assert result["status"] == "not_applicable"
        assert result["checks"] == []
    summary = summarize_constraint_trials([[evaluate_constraints({}, {})]])
    assert summary["counts"]["not_applicable"] == 1
    assert summary["satisfaction_rate_all_trials"] is None


@pytest.mark.parametrize("satisfied,status", [(True, "satisfied"), (False, "failed")])
def test_explicit_sourced_execution_check(satisfied, status):
    result = evaluate_constraints(["collision_avoidance"], explicit("collision_avoidance", satisfied))
    assert result["status"] == status


@pytest.mark.parametrize("record", [True, {"satisfied": True}, {"satisfied": "true", "source": "fixture"}])
def test_unsourced_or_nonboolean_checks_are_unknown(record):
    result = evaluate_constraints(["content_preservation"], {"constraint_checks": {"content_preservation": record}})
    assert result["status"] == "unverified"


def test_collision_measurements_require_actual_effect_and_all_adjustments():
    compiled = {"constraints": ["collision_avoidance"], "force_scale": .8, "approach_height_delta_m": .03}
    measurements = {"collision_free": True, "force_scale": .8, "approach_height_delta_m": .03,
                    "away_from_fragile_neighbor": True}
    feedback = {"source": "fixture:sensor", "measurements": measurements}
    assert evaluate_constraints(compiled, feedback)["status"] == "satisfied"
    measurements["collision_free"] = False
    feedback.update(explicit("collision_avoidance", True))
    assert evaluate_constraints(compiled, feedback)["status"] == "failed"
    del measurements["force_scale"]
    feedback.pop("constraint_checks")
    assert evaluate_constraints(compiled, feedback)["status"] == "failed"
    measurements["collision_free"] = True
    assert evaluate_constraints(compiled, feedback)["status"] == "unverified"


def test_content_preservation_measures_spillage_direction_and_velocity():
    compiled = {"constraints": ["content_preservation"], "velocity_scale": .5}
    measured = {"content_preserved": True, "approach_direction": [0, 0, -1], "velocity_scale": .5}
    feedback = {"source": "fixture:post_execution", "measurements": measured}
    assert evaluate_constraints(compiled, feedback)["status"] == "satisfied"
    measured["approach_direction"] = [1, 0, 0]
    assert evaluate_constraints(compiled, feedback)["status"] == "failed"
    measured["velocity_scale"] = math.nan
    assert evaluate_constraints(compiled, feedback)["status"] == "failed"
    measured["approach_direction"] = [0, 0, -1]
    assert evaluate_constraints(compiled, feedback)["status"] == "unverified"


def test_partial_observed_violation_overrides_unsourced_or_conflicting_pass():
    feedback = {"source": "fixture:collision", "measurements": {"path_collision_free": False},
                **explicit("occlusion_handling", True)}
    assert evaluate_constraints(["occlusion_handling"], feedback)["status"] == "failed"


def test_support_prerequisite_is_completed_before_the_target_grasp():
    compiled = {"constraints": ["support_dependency"], "prerequisites": ["upper"]}
    feedback = {"source": "fixture:execution_order", "measurements": {"completed_targets_before_grasp": ["upper"]}}
    assert evaluate_constraints(compiled, feedback)["status"] == "satisfied"
    feedback["measurements"]["completed_targets_before_grasp"] = []
    assert evaluate_constraints(compiled, feedback)["status"] == "failed"


def test_occlusion_requires_measured_lateral_clearance():
    compiled = {"constraints": ["occlusion_handling"], "path_validated": True}
    feedback = {"source": "fixture:path_receipt", "measurements": {"path_collision_free": True, "approach": "lateral"}}
    assert evaluate_constraints(compiled, feedback)["status"] == "satisfied"
    feedback["measurements"]["path_collision_free"] = False
    assert evaluate_constraints(compiled, feedback)["status"] == "failed"


def test_trial_denominators_preserve_failed_retry_prefix_and_unknown():
    passing = evaluate_constraints(["collision_avoidance"], explicit("collision_avoidance"))
    failing = evaluate_constraints(["collision_avoidance"], explicit("collision_avoidance", False))
    unknown = evaluate_constraints(["collision_avoidance"], {})
    none = evaluate_constraints({}, {})
    summary = summarize_constraint_trials([[failing, passing], [passing], [unknown], [none], []])
    assert summary["trials"] == 5 and summary["attempts"] == 5
    assert summary["active_trials"] == 3
    assert summary["counts"] == {"satisfied": 1, "failed": 1, "unverified": 2, "not_applicable": 1}
    assert summary["satisfaction_rate_all_trials"] == .2
    assert summary["satisfaction_rate_active_trials"] == pytest.approx(1 / 3)


def clock(*values):
    return iter(values).__next__


def timed_record(*, warmup=False):
    timer = PhaseTimer(clock=clock(0, 1_000_000, 3_000_000, 4_000_000, 9_000_000, 10_000_000), warmup=warmup)
    with timer.phase("model"):
        pass
    with timer.phase("execution"):
        pass
    return timer.finish()


def test_stage_timings_are_disjoint_and_balance_total():
    record = timed_record()
    assert record["phase_ns"] == {"model": 2_000_000, "execution": 5_000_000}
    assert record["total_ns"] == 10_000_000 and record["unattributed_ns"] == 3_000_000
    assert record["events"][0]["end_ns"] <= record["events"][1]["start_ns"]


def test_nested_timer_and_premature_finish_are_rejected_without_losing_outer_phase():
    timer = PhaseTimer(clock=clock(0, 1, 3, 4))
    with timer.phase("model"):
        with pytest.raises(RuntimeError):
            with timer.phase("retrieval"):
                pass
        with pytest.raises(RuntimeError):
            timer.finish()
    assert timer.finish()["phase_ns"] == {"model": 2}
    assert timer.finish()["total_ns"] == 4


def test_timing_records_errors_without_excluding_their_latency():
    timer = PhaseTimer(clock=clock(0, 1_000_000, 5_000_000, 8_000_000))
    with pytest.raises(ValueError):
        with timer.phase("model"):
            raise ValueError("fixture failure")
    record = timer.finish()
    result = summarize_timings([record, timed_record(), timed_record(warmup=True)])
    assert result["included_trials"] == 2 and result["excluded_warmups"] == 1
    assert result["error_trials"] == 1
    assert result["mean_total_ms"] == 9
    assert result["mean_phase_ms"]["model"] == 3
    assert result["mean_phase_ms"]["execution"] == 2.5


def test_warmup_inclusion_is_explicit_and_empty_means_are_missing():
    record = timed_record(warmup=True)
    assert summarize_timings([record])["mean_total_ms"] is None
    included = summarize_timings([record], include_warmups=True)
    assert included["included_trials"] == 1 and included["mean_total_ms"] == 10


def test_nonmonotonic_and_unbalanced_durations_are_rejected():
    timer = PhaseTimer(clock=clock(2, 1))
    with pytest.raises(ValueError):
        with timer.phase("model"):
            pass
    record = timed_record()
    record["total_ns"] += 1
    with pytest.raises(ValueError):
        summarize_timings([record])


def test_summary_rejects_overlapping_intervals_even_when_totals_balance():
    record = timed_record()
    record["events"][1]["start_ns"] = 2_000_000
    record["events"][1]["end_ns"] = 7_000_000
    with pytest.raises(ValueError, match="disjoint"):
        summarize_timings([record])


def test_summary_rejects_phase_totals_changed_without_matching_intervals():
    record = timed_record()
    record["phase_ns"]["model"] += 1
    record["unattributed_ns"] -= 1
    with pytest.raises(ValueError, match="Phase totals"):
        summarize_timings([record])


def test_failure_outside_timed_phase_preserves_timer_status_and_counts_trial_error():
    failed = timed_record()
    failed["trial_status"] = "error"
    passed = timed_record()
    passed["trial_status"] = "evaluated"
    result = summarize_timings([failed, passed])
    assert failed["status"] == "completed"
    assert result["error_trials"] == 1
    assert result["included_trials"] == 2
    assert result["mean_total_ms"] == 10
    assert result["mean_phase_ms"]["execution"] == 5


def test_optional_trial_status_rejects_unknown_outcome_labels():
    record = timed_record()
    record["trial_status"] = "unknown"
    with pytest.raises(ValueError, match="trial_status"):
        summarize_timings([record])
