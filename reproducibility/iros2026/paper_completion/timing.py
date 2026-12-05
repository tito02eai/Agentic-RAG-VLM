"""Instrument future trials with monotonic, disjoint stage timings."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter_ns
from typing import Callable, Mapping, Sequence, Any


PHASES = {"observe", "perception", "clip", "model", "retrieval", "planning", "kinematics", "execution", "verification"}


class PhaseTimer:
    """One trial timer; every phase occupies an exclusive wall-clock interval.

    The adapter must complete remote/device work before leaving a phase.
    An asynchronous device adapter supplies its own synchronization there.
    """

    def __init__(self, *, clock: Callable[[], int] = perf_counter_ns, warmup: bool = False):
        if type(warmup) is not bool:
            raise ValueError("warmup must be an explicit boolean.")
        self.clock = clock
        self.warmup = warmup
        self.last_ns = None
        self.start_ns = self._now()
        self.active = None
        self.events = []
        self.finished = None

    def _now(self):
        value = self.clock()
        if type(value) is not int or value < 0 or (self.last_ns is not None and value < self.last_ns):
            raise ValueError("The nanosecond clock must be monotonic and return nonnegative integers.")
        self.last_ns = value
        return value

    @contextmanager
    def phase(self, name: str):
        if name not in PHASES:
            raise ValueError(f"Unknown timing phase: {name}")
        if self.finished is not None or self.active is not None:
            raise RuntimeError("Phases must be disjoint and precede finish().")
        start = self._now()
        self.active = name
        status = "completed"
        try:
            yield
        except BaseException:
            status = "error"
            raise
        finally:
            self.active = None
            end = self._now()
            self.events.append({"phase": name, "start_ns": start - self.start_ns,
                                "end_ns": end - self.start_ns, "duration_ns": end - start, "status": status})

    def finish(self) -> dict[str, Any]:
        if self.active is not None:
            raise RuntimeError("Finish the active phase before finishing the trial.")
        if self.finished is None:
            end = self._now()
            phases = defaultdict(int)
            for event in self.events:
                phases[event["phase"]] += event["duration_ns"]
            total = end - self.start_ns
            self.finished = {"evidence_kind": "new_instrumented_trial", "clock": "monotonic_nanoseconds",
                             "warmup": self.warmup, "total_ns": total, "phase_ns": dict(phases),
                             "unattributed_ns": total - sum(phases.values()), "events": deepcopy(self.events),
                             "status": "error" if any(event["status"] == "error" for event in self.events) else "completed"}
        return deepcopy(self.finished)


def summarize_timings(records: Sequence[Mapping[str, Any]], *, include_warmups: bool = False) -> dict[str, Any]:
    """Use all selected recorded trials, including failures, in each mean."""
    if type(include_warmups) is not bool:
        raise ValueError("include_warmups must be a boolean.")
    selected = []
    for record in records:
        if record.get("evidence_kind") != "new_instrumented_trial" or type(record.get("warmup")) is not bool:
            raise ValueError("Use explicitly labelled instrumented trial records.")
        total, other = record.get("total_ns"), record.get("unattributed_ns")
        phases = record.get("phase_ns")
        if (type(total) is not int or type(other) is not int or min(total, other) < 0
                or not isinstance(phases, Mapping) or set(phases) - PHASES
                or any(type(value) is not int or value < 0 for value in phases.values())
                or sum(phases.values()) + other != total):
            raise ValueError("Timing durations must be finite nonnegative integer nanoseconds with balanced totals.")
        events = record.get("events")
        if not isinstance(events, list):
            raise ValueError("Recorded stage intervals are required.")
        measured = defaultdict(int)
        previous_end = 0
        for event in events:
            if (event.get("phase") not in PHASES or event.get("status") not in {"completed", "error"}
                    or any(type(event.get(key)) is not int for key in ("start_ns", "end_ns", "duration_ns"))
                    or not previous_end <= event["start_ns"] <= event["end_ns"] <= total
                    or event["duration_ns"] != event["end_ns"] - event["start_ns"]):
                raise ValueError("Recorded stage intervals must be disjoint and match their durations.")
            previous_end = event["end_ns"]
            measured[event["phase"]] += event["duration_ns"]
        if dict(measured) != dict(phases):
            raise ValueError("Phase totals differ from recorded intervals.")
        expected_status = "error" if any(event["status"] == "error" for event in events) else "completed"
        if record.get("status") != expected_status:
            raise ValueError("Timer status differs from recorded phase outcomes.")
        if "trial_status" in record and (not isinstance(record["trial_status"], str)
                                         or record["trial_status"] not in {"error", "evaluated"}):
            raise ValueError("Optional trial_status must be error or evaluated.")
        if include_warmups or not record["warmup"]:
            selected.append(record)
    count = len(selected)
    return {"recorded_trials": len(records), "included_trials": count,
            "excluded_warmups": sum(record["warmup"] for record in records) if not include_warmups else 0,
            "include_warmups": include_warmups,
            "error_trials": sum(row.get("status") == "error" or row.get("trial_status") == "error" for row in selected),
            "mean_total_ms": sum(row["total_ns"] for row in selected) / count / 1e6 if count else None,
            "mean_phase_ms": {name: sum(row["phase_ns"].get(name, 0) for row in selected) / count / 1e6
                              for name in sorted(PHASES)} if count else {},
            "mean_unattributed_ms": sum(row["unattributed_ns"] for row in selected) / count / 1e6 if count else None,
            "denominator": "all included timed trials, including recorded errors; missing phases contribute zero"}
