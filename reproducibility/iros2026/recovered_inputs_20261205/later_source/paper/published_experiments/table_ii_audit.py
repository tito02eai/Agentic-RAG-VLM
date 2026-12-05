"""Check the Table II percentages against the published denominators, not trial logs."""

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path


def compatible_counts(rate, total):
    precision = Decimal("0.1")
    return [n for n in range(total + 1)
            if (Decimal(100 * n) / total).quantize(precision, ROUND_HALF_UP) == Decimal(str(rate))]


def main():
    root = Path(__file__).resolve().parent
    archive = json.loads((root / "results.json").read_text(encoding="utf-8"))
    setup = archive["protocol_as_reported"]
    n_per_task = setup["trials_per_task_as_reported"]
    totals = [len(setup["tasks"][category]) * n_per_task for category in ("SG", "IT", "LH")]
    total = sum(totals)
    if total != setup["trials_per_configuration_as_reported"]:
        raise ValueError("Task list does not match the reported per-configuration trial count")
    print(f"Published Table II denominators: SG={totals[0]}, IT={totals[1]}, LH={totals[2]}, overall={total}")
    print("Compatible counts assuming ordinary rounding of integer successes; NOT recovered trial records.")
    table = next(block for block in archive["tables"] if block["table"] == "II")
    for name, sg, it, lh, overall, _ in table["rows"]:
        category_counts = [compatible_counts(rate, n) for rate, n in zip((sg, it, lh), totals, strict=True)]
        overall_counts = compatible_counts(overall, total)
        if any(len(counts) != 1 for counts in [*category_counts, overall_counts]):
            raise ValueError(f"Ambiguous count or inconsistent percentage: {name}")
        implied = [counts[0] for counts in category_counts]
        if sum(implied) != overall_counts[0]:
            raise ValueError(f"Category totals do not match the overall percentage: {name}")
        row = ", ".join(f"{s}/{n}" for s, n in zip(implied, totals, strict=True))
        print(f"{name}: {row}; overall {overall_counts[0]}/{total} -> {overall}%")
    print(f"The {len(table['rows'])} listed configurations imply {len(table['rows']) * total} nominal trial slots.")
    print("The separately reported five-run summary is not included in this total.")


if __name__ == "__main__":
    main()
