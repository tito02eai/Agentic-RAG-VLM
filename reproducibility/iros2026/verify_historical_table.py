"""Recount Table II from the recovered analytical trial archive, without rerunning it."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from archive_integrity import read_verified


ARCHIVE_SHA256 = "49e01f6475ccd38e5d8a1d00594be515d6a8cc3e60621e71035aa41b9e3baf7b"
GROUPS = {"single_grasp": 6, "interactive": 4, "long_horizon": 2}
# Values and order from Table II: SG, IT, LH, overall.
PAPER_RATES = {
    "Full System": [91.7, 64.2, 66.7, 78.3],
    "w/o Recovery": [63.3, 33.3, 23.3, 46.7],
    "w/o Memory": [91.7, 64.2, 55.0, 76.4],
    "w/o Scene Graph": [91.7, 25.0, 66.7, 65.3],
    "Heuristic": [100.0, 25.0, 98.3, 74.7],
    "w/o RAG": [50.0, 0.0, 0.0, 25.0],
    "VLM-Only": [50.0, 0.0, 0.0, 25.0],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Recovered 4f88288 ablation_results.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    archived = json.loads(read_verified(args.archive, ARCHIVE_SHA256))
    if archived.keys() != PAPER_RATES.keys():
        raise ValueError("Unexpected set of archived configurations.")

    seen_grid = None
    result = {}
    for config, expected in PAPER_RATES.items():
        trials = archived[config]["trial_data"]
        keys = {(row["category"], row["task_id"], row["trial"]) for row in trials}
        task_groups = Counter(category for category, _ in {(cat, task) for cat, task, _ in keys})
        if task_groups != GROUPS or len(keys) != len(trials) or len(trials) != 360:
            raise ValueError(f"Incomplete or duplicate trials for {config}.")
        if any(set(range(30)) != {t for c, name, t in keys if c == group and name == task}
               for group, task in {(c, n) for c, n, _ in keys}):
            raise ValueError(f"Nonconsecutive trial IDs for {config}.")
        if seen_grid is not None and keys != seen_grid:
            raise ValueError(f"Different task and trial IDs for {config}.")
        seen_grid = keys

        successes = Counter()
        for row in trials:
            if row["config"] != config or type(row["success"]) is not bool:
                raise ValueError(f"Invalid archived outcome in {config}.")
            successes[row["category"]] += int(row["success"])
        counts = {group: {"succeeded": successes[group], "trials": size * 30} for group, size in GROUPS.items()}
        counts["overall"] = {"succeeded": sum(successes.values()), "trials": len(trials)}
        for row in counts.values():
            row["success_percent"] = round(100 * row["succeeded"] / row["trials"], 1)
        if [row["success_percent"] for row in counts.values()] != expected:
            raise ValueError(f"Recount differs from the published percentages for {config}.")
        result[config] = counts

    report = {
        "scope": "Recount of recovered analytical trials; no new model calls or simulator runs.",
        "archive_sha256": ARCHIVE_SHA256,
        "historical_commit": "4f8828876cc325d312a652bc48b4554cc3d3820b",
        "paper": "https://arxiv.org/html/2606.31200v1#S5.SS2",
        "trial_grid_matches_across_archived_configurations": True,
        "trial_grid_does_not_attest_to_identical_observations": True,
        "configurations": result,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print("All seven archived 360-trial groups match Table II.")


if __name__ == "__main__":
    main()

