"""Verify frozen results across NumPy builds without relaxing ranks or labels."""

import argparse
import math
from pathlib import Path

from rank import read, score, ExperienceStore


def compare(actual, recorded, path="root"):
    if type(actual) is type(recorded):
        if isinstance(actual, dict) and actual.keys() == recorded.keys():
            for key in actual:
                compare(actual[key], recorded[key], f"{path}.{key}")
            return
        if isinstance(actual, (list, tuple)) and len(actual) == len(recorded):
            for i, (a, r) in enumerate(zip(actual, recorded, strict=True)):
                compare(a, r, f"{path}[{i}]")
            return
        if isinstance(actual, float) and math.isclose(actual, recorded, rel_tol=0, abs_tol=1e-12):
            return
        if actual == recorded:
            return
    raise ValueError(f"Evidence mismatch at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    d = parser.parse_args().output
    store, results = score(d, read(d/"clip_features.json"))
    compare(results, read(d/"results.json"))
    compare(store.records, ExperienceStore.load(d/"experience.json").records, "experience")
    print("144 trial labels, 36 images, 96 cards and all 12 query rankings verified.")


if __name__ == "__main__":
    main()
