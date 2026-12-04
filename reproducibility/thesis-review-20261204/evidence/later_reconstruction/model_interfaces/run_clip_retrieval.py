"""Reevaluate HAA-RAG on declared RGB images with the paper's CLIP encoder."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "implementation"))
from agentic_rag_vlm.experience import ExperienceStore
from agentic_rag_vlm.retrieval import HAARetriever, NoCompatibleExperience
from agentic_rag_vlm.visual import CLIPVisualEncoder


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_image(row, base):
    path = (base / row["rgb"]).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"Image is missing or outside the manifest directory: {row['rgb']}")
    if row["origin"] not in ("archived", "new_render", "new_capture"):
        raise ValueError("Declare archived, new_render or new_capture for every image.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Image hash mismatch: {row['rgb']}")
    with Image.open(path) as image:
        image.verify()
    return path


def image_features(encoder, paths):
    return np.concatenate([encoder.encode(paths[i:i+8]) for i in range(0, len(paths), 8)])


def metrics(ranked, expected_affordance):
    matches = [e["affordance_type"] == expected_affordance for e in ranked]
    first_positive = next((i + 1 for i, row in enumerate(ranked)
                           if matches[i] and row["outcome"] == 1), None)
    return {
        "P@1": float(bool(matches and matches[0])),
        "P@3": sum(matches[:3]) / 3,
        "MRR": 0. if first_positive is None else 1. / first_positive,
        "affordance_match": sum(matches) / len(matches) if matches else 0.,
    }


def visual_baseline(target, vector, records):
    category_matches = [
        (1. if row["category"] == target.category else .5, row)
        for row in records if row["category"] == target.category or row["superclass"] == target.superclass
    ]
    category_matches.sort(key=lambda match: (-match[0], match[1]["id"]))
    candidates = category_matches[:30]
    def rank(match):
        row = match[1]
        feature = np.asarray(row["visual_embedding"])
        cosine = vector @ feature / (np.linalg.norm(vector) * np.linalg.norm(feature))
        return (-float(cosine), row["id"])
    return [row for _, row in sorted(candidates, key=rank)[:3]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-bank", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "clip-vit-large-patch14")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if not args.check_inputs and not args.output:
        parser.error("A new output path is required for evaluation.")
    historical = read_json(args.historical_bank)
    bank_ids = {row["exp_id"] for row in historical}
    if len(historical) != 116 or len(bank_ids) != 116:
        raise ValueError("The reconstruction expects the 116-entry historical analytical bank.")
    manifest = read_json(args.images)
    references = {row["exp_id"]: row for row in manifest["reference_images"]}
    queries = manifest["queries"]
    if set(references) != bank_ids or len(manifest["reference_images"]) != 116:
        raise ValueError("Provide exactly one explicitly sourced RGB reference for each historical experience.")
    if len(queries) != 12 or len({query["id"] for query in queries}) != 12:
        raise ValueError("Provide 12 distinct retrieval queries.")
    query_hashes = {query["sha256"] for query in queries}
    if len(query_hashes) != 12:
        raise ValueError("Provide 12 distinct query image files by hash.")
    if {item["sha256"] for item in references.values()} & query_hashes:
        raise ValueError("A query cannot repeat a reference image byte for byte.")
    for ref in references.values():
        if not isinstance(ref["superclass"], str) or not ref["superclass"].strip():
            raise ValueError("Every reference image needs an explicit superclass.")
    for query in queries:
        for key in ("id", "category", "superclass", "affordance_type", "material", "region"):
            if not isinstance(query[key], str) or not query[key].strip():
                raise ValueError(f"Missing query field: {key}")
        if type(query["fragility"]) not in (int, float) or not 0 <= query["fragility"] <= 1:
            raise ValueError("Query fragility must be in [0, 1].")
    base = args.images.resolve().parent
    bank_paths = [checked_image(references[row["exp_id"]], base) for row in historical]
    query_paths = [checked_image(query, base) for query in queries]
    print("Verified image bytes for 116 labeled analytical records and 12 queries.")
    if args.check_inputs:
        return
    encoder = CLIPVisualEncoder(args.model, device="cpu")
    vectors = image_features(encoder, bank_paths)
    query_vectors = image_features(encoder, query_paths)
    domain = "reconstructed_franka_analytical"
    store = ExperienceStore(embedding_space=encoder.embedding_space, domain=domain)
    for row, feature, path in zip(historical, vectors, bank_paths):
        ref = references[row["exp_id"]]
        store.add({
            "id": str(row["exp_id"]), "category": row["category"], "superclass": ref["superclass"],
            "affordance_type": row["affordance_type"], "material": row["material"],
            "fragility": row["fragility"], "region": row["graspable_region"],
            "strategy": {"force_n": row["grasp_params"]["force"], "aperture_m": row["grasp_params"]["gripper_width"],
                         "approach": "analytical_angle", "synergy": row["grasp_type"]},
            "outcome": int(row["success"]), "visual_embedding": feature.tolist(),
            "provenance": {"domain": domain, "source_episode": f"historical_seed42:{row['exp_id']}",
                           "evidence_kind": "synthetically_labelled_analytical_experience",
                           "image_sha256": ref["sha256"], "observation_image": path.relative_to(base).as_posix(),
                           "image_origin": ref["origin"]},
        })
    retriever = HAARetriever(store)
    records = store.records
    by_id = {item["id"]: item for item in records}
    results = []
    for query, vector in zip(queries, query_vectors):
        target = SimpleNamespace(name=query["id"], **{k: query[k] for k in (
            "category", "superclass", "affordance_type", "material", "fragility", "region"
        )})
        try:
            ranked = retriever.retrieve(target, vector, embedding_space=encoder.embedding_space).ranked_cards
        except NoCompatibleExperience:
            ranked = ()
        haa = [by_id[item["card_id"]] for item in ranked]
        visual = visual_baseline(target, vector, records)
        results.append({"id": target.name, "query_image_sha256": query["sha256"],
                        "HAA-RAG": {"ranked_ids": [v["id"] for v in haa], **metrics(haa, query["affordance_type"])},
                        "CLIP-Only": {"ranked_ids": [v["id"] for v in visual], **metrics(visual, query["affordance_type"])}})
    names = ("HAA-RAG", "CLIP-Only")
    summary = {group: {metric: float(np.mean([row[group][metric] for row in results]))
                       for metric in ("P@1", "P@3", "MRR", "affordance_match")} for group in names}
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump({"scope": "new retrieval reconstruction on the supplied image set",
                   "image_manifest_sha256": hashlib.sha256(args.images.read_bytes()).hexdigest(),
                   "source_bank_sha256": hashlib.sha256(args.historical_bank.read_bytes()).hexdigest(),
                   "embedding_space": store.embedding_space, "num_queries": len(results),
                   "kb_size": len(records), "summary": summary, "queries": results}, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
