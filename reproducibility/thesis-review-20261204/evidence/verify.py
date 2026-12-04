"""Read-only verification of the preserved analytical results. Python 3.9+."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
import sys


MANIFEST = "SHA256SUMS.json"
RESULTS = "historical_source/results/iros2026"

# Order follows Table II in Agentic-RAG-VLM_arxiv_source.zip. Percentages
# are transcribed at the precision printed in the manuscript.
CATEGORIES = ("single_grasp", "interactive", "long_horizon")
TASKS = {
    "single_grasp": ("SG_red_cup", "SG_green_apple", "SG_blue_bottle",
                     "SG_banana", "SG_small_cube", "SG_white_bowl"),
    "interactive": ("IT_cup_near_vase", "IT_ball_behind_box",
                    "IT_apple_near_glass", "IT_phone_near_vase"),
    "long_horizon": ("LH_clear_table", "LH_all_fruits"),
}
TABLE_II = {
    "Full System":     (282, (91.7, 64.2, 66.7, 78.3)),
    "w/o Recovery":    (168, (63.3, 33.3, 23.3, 46.7)),
    "w/o Memory":      (275, (91.7, 64.2, 55.0, 76.4)),
    "w/o Scene Graph": (235, (91.7, 25.0, 66.7, 65.3)),
    "Heuristic":       (269, (100.0, 25.0, 98.3, 74.7)),
    "w/o RAG":         (90,  (50.0, 0.0, 0.0, 25.0)),
    "VLM-Only":        (90,  (50.0, 0.0, 0.0, 25.0)),
}
TABLE_IV = {
    "HAA-RAG": (91.7, 91.7, 0.917, 91.7),
    "CLIP-Only": (66.7, 66.7, 0.729, 63.3),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_keys)


def package_file(root, relative):
    # Also reject Windows drive-relative paths, alternate data streams and
    # network paths when the verifier happens to run on Linux.
    parts = relative.split("/")
    require(not PureWindowsPath(relative).anchor and "\\" not in relative
            and ":" not in relative and all(p not in ("", ".", "..") for p in parts),
            f"Invalid package path: {relative!r}")
    target = root.joinpath(*parts)
    require(target.resolve(strict=True).is_relative_to(root),
            f"Path resolves outside the package: {relative}")
    require(target.is_file(), f"Expected a regular file: {relative}")
    return target


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(root):
    manifest = read_json(package_file(root, MANIFEST))
    require(manifest["algorithm"] == "SHA-256", "Expected SHA-256 in the manifest")
    files = manifest["files"]
    require(isinstance(files, dict) and files and MANIFEST not in files,
            "Invalid or self-referential manifest")

    for name, expected in files.items():
        require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected),
                f"Invalid SHA-256 for {name}")
        require(sha256(package_file(root, name)) == expected, f"SHA-256 mismatch: {name}")

    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    extra = sorted(on_disk - set(files) - {MANIFEST})
    require(not extra, f"Unlisted file(s): {extra}")
    print(f"SHA-256 OK: {len(files)} listed files.")


def verify_table_ii(root):
    data = read_json(package_file(root, f"{RESULTS}/ablation_results.json"))
    require(set(data) == set(TABLE_II), "Table II configuration set differs")
    expected_keys = {(category, task, trial) for category, tasks in TASKS.items()
                     for task in tasks for trial in range(30)}
    transcript = read_json(package_file(root, "provenance/run_history/解析主批次_终端摘录.json"))
    terminal_counts = {}
    active = None
    for line in transcript["redacted_terminal_excerpt"]:
        value = line["text"].strip()
        heading = re.fullmatch(r"EXPERIMENT: SOTA Comparison \[(.+)\]", value)
        if heading:
            active = heading.group(1)
        row = re.fullmatch(r"=> (\w+): [\d.]+% \((\d+)/(\d+)\)", value)
        if row:
            task, wins, total = row.groups()
            require((active, task) not in terminal_counts, "Duplicate terminal task summary")
            terminal_counts[active, task] = (int(wins), int(total))
    require(len(terminal_counts) == len(TABLE_II) * sum(map(len, TASKS.values())),
            "Incomplete terminal task summaries")
    print("Table II | configuration | successes/trials | SG / IT / LH / overall (%)")
    for config, (expected_successes, published) in TABLE_II.items():
        group = data[config]
        require(group["config"] == config, f"{config}: incorrect group label")
        seen = set()
        totals = Counter()
        successes = Counter()
        successes_per_task = Counter()
        for row in group["trial_data"]:
            key = (row["category"], row["task_id"], row["trial"])
            require(type(row["trial"]) is int and key in expected_keys and key not in seen,
                    f"{config}: duplicate or unexpected trial {key}")
            require(row["config"] == config and type(row["success"]) is bool,
                    f"{config}: invalid flag or configuration at {key}")
            seen.add(key)
            totals[row["category"]] += 1
            successes[row["category"]] += row["success"]
            successes_per_task[row["task_id"]] += row["success"]
        require(seen == expected_keys, f"{config}: incomplete task/trial coverage")
        for task, wins in successes_per_task.items():
            require(terminal_counts.get((config, task)) == (wins, 30),
                    f"{config}/{task}: historical terminal counts disagree with trial JSON")
        count = sum(successes.values())
        require(count == expected_successes, f"{config}: expected {expected_successes}, got {count}")
        rates = [100 * successes[c] / totals[c] for c in CATEGORIES] + [100 * count / len(seen)]
        for category, rate in zip((*CATEGORIES, "overall"), rates):
            stored = group["summary"][category]["mean"]
            require(math.isclose(rate, stored, abs_tol=1e-8),
                    f"{config}/{category}: trial recount and JSON summary differ")
        rounded = tuple(round(rate, 1) for rate in rates)
        require(rounded == published, f"{config}: rates disagree with Table II: {rounded}")
        rates_text = " / ".join(f"{rate:.1f}" for rate in rounded)
        print(f"  {config}: {count}/{len(seen)} | {rates_text}")
    print(f"Historical terminal output matched all {len(terminal_counts)} task summaries.")


def verify_table_iv(root):
    data = read_json(package_file(root, f"{RESULTS}/retrieval_results.json"))
    require(data["num_queries"] == 12 and data["kb_size"] == 116,
            "Table IV: query or knowledge-bank count differs")
    print("Table IV | archived summaries | P@1 (%) / P@3 (%) / MRR / aff. match (%)")
    for method, published in TABLE_IV.items():
        values = [data[method][key] for key in ("P@1", "P@3", "MRR", "affordance_match")]
        require(all(type(v) in (int, float) and 0 <= v <= 1 for v in values),
                f"Table IV: invalid stored metric for {method}")
        p1, p3, mrr, match = values
        reported = (round(100 * p1, 1), round(100 * p3, 1), round(mrr, 3), round(100 * match, 1))
        require(reported == published, f"Table IV: archived {method} metrics disagree: {reported}")
        print(f"  {method}: {reported[0]:.1f} / {reported[1]:.1f} / {reported[2]:.3f} / {reported[3]:.1f}")
    print("  12 queries, 116 entries. No per-query rankings in the archived result JSON.")


def verify_source_and_bank(root):
    inventory = read_json(package_file(root, "provenance/git_files.json"))
    for item in inventory["files"]:
        path = package_file(root, "historical_source/" + item["path"])
        raw = path.read_bytes()
        header = ("blob %d\0" % len(raw)).encode("ascii")
        require(hashlib.sha1(header + raw).hexdigest() == item["git_blob"],
                f"Historical Git blob mismatch: {item['path']}")
    print(f"Git blob IDs OK: {len(inventory['files'])} historical files.")

    folder = "later_reconstruction/experience_bank/"
    bank = read_json(package_file(root, folder + "experience_bank_seed42.json"))
    report = read_json(package_file(root, folder + "verification.json"))
    require(len(bank) == len({row["exp_id"] for row in bank}) == report["records"] == 116,
            "Later export: unexpected number of entries or duplicate ID")
    require(len({row["object_name"] for row in bank}) == report["distinct_objects"] == 28,
            "Later export: unexpected number of object templates")
    flag_counts = Counter()
    for row in bank:
        require(type(row["success"]) is bool, "Later export: invalid success label")
        flag_counts[row["success"]] += 1
        require(len(row["text_embedding"]) == 128 and len(row["visual_embedding"]) == 64,
                "Later export: unexpected synthetic embedding size")
    require(flag_counts[True] == report["positive_labels"] == 80
            and flag_counts[False] == report["negative_labels"] == 36,
            "Later export: label counts disagree")
    archived_retrieval = package_file(root, f"{RESULTS}/retrieval_results.json")
    require(sha256(archived_retrieval) == report["archived_retrieval_sha256"]
            and read_json(archived_retrieval) == report["calculated_retrieval"],
            "Later reconstruction report does not correspond to archived retrieval results")
    require(sha256(package_file(root, "historical_source/run_full_experiments.py"))
            == report["source_runner_sha256"], "Source runner differs from the export report")
    print("Later export checked: 116 entries, 28 object templates, 80 positive labels.")


def verify_recovery_and_scene_summaries(root):
    trials = read_json(package_file(root, f"{RESULTS}/ablation_results.json"))
    recovery = read_json(package_file(root, f"{RESULTS}/recovery_effectiveness.json"))["results"]
    early = read_json(package_file(root, "provenance/table_iii_history/Qle1.json"))["results"]
    labels = ("SG", "IT", "LH")
    for variant, config, printed_times in (
            ("with_recovery", "Full System", (2.3, 3.5, 9.1)),
            ("without_recovery", "w/o Recovery", (1.7, 2.5, 5.8))):
        for category, label, seconds in zip(CATEGORIES, labels, printed_times):
            rows = [row for row in trials[config]["trial_data"] if row["category"] == category]
            rate = round(100 * sum(row["success"] for row in rows) / len(rows), 1)
            require(rate == recovery[variant][label]["success_rate"],
                    f"Table III: success rate differs at {variant}/{label}")
            require(early[variant][label]["exec_time_mean"]
                    == recovery[variant][label]["exec_time_mean"] == seconds,
                    f"Table III: documented timing literal differs at {variant}/{label}")
    print("Table III: six success rates recounted. Six timing literals matched across versions; measurement unverified.")

    scene = read_json(package_file(root, f"{RESULTS}/scene_graph_results.json"))
    for label, success, constraints in (("No Scene Graph", 25.0, 0.0),
                                        ("+ Scene Graph", 58.3, 0.0),
                                        ("+ Constraints", 58.3, 75.0)):
        group = scene[label]
        require(group["total_trials"] == 120
                and round(group["success_rate"], 1) == success
                and group["constraint_satisfaction"] == constraints,
                f"Table V: archived scene-graph summary differs at {label}")
    print("Table V: archived summaries matched. Constraint metric counts non-empty inferred lists.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Package directory (defaults to the directory containing this script)")
    args = parser.parse_args()
    try:
        root = args.root.resolve(strict=True)
        verify_files(root)
        verify_table_ii(root)
        verify_table_iv(root)
        verify_source_and_bank(root)
        verify_recovery_and_scene_summaries(root)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"CHECK FAILED: {exc}", file=sys.stderr)
        return 1
    print("OK. Checked saved records only. No models, simulators or experimental code were executed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
