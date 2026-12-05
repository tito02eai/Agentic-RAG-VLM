"""Reevaluate HAA-RAG on declared RGB images with the paper's CLIP encoder."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from agentic_rag_vlm.experience import ExperienceStore
from agentic_rag_vlm.retrieval import HAARetriever, NoCompatibleExperience
from agentic_rag_vlm.visual import CLIPVisualEncoder


def read_json(path):
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=reject_constant)


def nonempty_string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid field: {field}")


def finite_number(value, field, *, minimum=0., maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{field} is outside its allowed range")


def checked_image(row, base):
    nonempty_string(row.get("rgb"), "rgb")
    path = (base / row["rgb"]).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"Image is missing or outside the manifest directory: {row['rgb']}")
    if row.get("origin") not in ("archived", "new_render", "new_capture"):
        raise ValueError("Declare archived, new_render or new_capture for every image.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row.get("sha256"):
        raise ValueError(f"Image hash mismatch: {row['rgb']}")
    with Image.open(path) as image:
        image.verify()
    return path


def validate_inputs(historical, manifest, base):
    if not isinstance(historical, list) or len(historical) != 116:
        raise ValueError("The reconstruction expects the 116-entry historical analytical bank.")
    bank_ids = set()
    for row in historical:
        if not isinstance(row, dict) or type(row.get("exp_id")) is not int:
            raise ValueError("Every historical experience needs an integer exp_id.")
        bank_ids.add(row["exp_id"])
        for key in ("object_name", "category", "affordance_type", "material", "graspable_region", "grasp_type"):
            nonempty_string(row.get(key), key)
        if type(row.get("success")) is not bool:
            raise ValueError("Historical success must be an explicit boolean label.")
        finite_number(row.get("fragility"), "fragility", maximum=1.)
        params = row.get("grasp_params")
        if not isinstance(params, dict):
            raise ValueError("Historical grasp_params must be an object.")
        for key in ("gripper_width", "force"):
            finite_number(params.get(key), key)
    if len(bank_ids) != 116:
        raise ValueError("Historical exp_id values must be unique.")
    if not isinstance(manifest, dict):
        raise ValueError("The image manifest must be an object.")
    refs, queries = manifest.get("reference_images"), manifest.get("queries")
    if not isinstance(refs, list) or len(refs) != 116:
        raise ValueError("Provide 116 reference-image mappings.")
    references = {}
    for ref in refs:
        if not isinstance(ref, dict) or type(ref.get("exp_id")) is not int:
            raise ValueError("Each reference needs an integer exp_id.")
        if ref["exp_id"] in references:
            raise ValueError(f"Duplicate reference exp_id: {ref['exp_id']}")
        nonempty_string(ref.get("superclass"), "superclass")
        references[ref["exp_id"]] = ref
    if set(references) != bank_ids:
        raise ValueError("Provide exactly one sourced RGB reference for each historical experience.")
    if not isinstance(queries, list) or len(queries) != 12:
        raise ValueError("Provide 12 distinct retrieval queries.")
    for query in queries:
        if not isinstance(query, dict):
            raise ValueError("Each query must be an object.")
        for key in ("id", "category", "superclass", "affordance_type", "material", "region"):
            nonempty_string(query.get(key), key)
        finite_number(query.get("fragility"), "query fragility", maximum=1.)
    if len({query["id"] for query in queries}) != 12:
        raise ValueError("Query IDs must be unique.")
    bank_paths = [checked_image(references[row["exp_id"]], base) for row in historical]
    query_paths = [checked_image(query, base) for query in queries]
    query_hashes = {query["sha256"] for query in queries}
    if len(query_hashes) != 12:
        raise ValueError("Provide 12 distinct query image files by hash.")
    if {ref["sha256"] for ref in references.values()} & query_hashes:
        raise ValueError("A query cannot repeat a reference image byte for byte.")
    return references, queries, bank_paths, query_paths


def image_features(encoder, paths, batch_size=8):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Encoder batch size must be positive.")
    batches = []
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        features = np.asarray(encoder.encode(batch), dtype=float)
        if features.shape != (len(batch), 768) or not np.isfinite(features).all():
            raise ValueError("CLIP ViT-L/14 must return finite 768-dimensional features for every image.")
        norms = np.linalg.norm(features, axis=1)
        if not np.allclose(norms, 1., rtol=1e-3, atol=1e-5):
            raise ValueError("CLIP image embeddings must have unit norm.")
        batches.append(features)
    return np.concatenate(batches) if batches else np.empty((0, 768))


def metrics(ranked, expected_affordance):
    top = ranked[:3]
    matches = [row["affordance_type"] == expected_affordance for row in top]
    first_positive = next((i + 1 for i, row in enumerate(top)
                           if matches[i] and row["outcome"] == 1), None)
    return {
        "P@1": float(bool(matches and matches[0])),
        "P@3": sum(matches) / 3,
        "MRR": 0. if first_positive is None else 1. / first_positive,
        "MRR@3": 0. if first_positive is None else 1. / first_positive,
        "affordance_match": sum(matches) / len(matches) if matches else 0.,
    }


def visual_baseline(target, vector, records):
    category_matches = [
        (1. if row["category"] == target.category else .5, row)
        for row in records if row["category"] == target.category or row["superclass"] == target.superclass
    ]
    category_matches.sort(key=lambda match: (-match[0], match[1]["id"]))
    candidates = category_matches[:30]
    ranked = []
    for category, row in candidates:
        feature = np.asarray(row["visual_embedding"], dtype=float)
        cosine = float(np.clip(vector @ feature / (np.linalg.norm(vector) * np.linalg.norm(feature)), -1., 1.))
        ranked.append({
            "card_id": row["id"], "category_score": category,
            "visual_score": cosine, "final_score": cosine,
            "outcome": row["outcome"], "negative_example": row["outcome"] == 0,
            "provenance": row["provenance"],
        })
    ranked.sort(key=lambda row: (-row["final_score"], row["card_id"]))
    return ranked[:3], {
        "store": len(records), "category_matches": len(category_matches),
        "category_top30": len(candidates), "visual_ranked": len(candidates),
        "affordance_filter": False, "failure_penalty": False,
    }


def evaluate_queries(retriever, queries, query_vectors):
    query_vectors = np.asarray(query_vectors, dtype=float)
    dimension = retriever.store.dimension
    if query_vectors.shape != (len(queries), dimension) or not np.isfinite(query_vectors).all():
        raise ValueError("Each query must have one finite embedding in the store feature space.")
    records = retriever.store.records
    by_id = {item["id"]: item for item in records}
    results = []
    for query, vector in zip(queries, query_vectors):
        attributes = {key: query[key] for key in (
            "category", "superclass", "affordance_type", "material", "fragility", "region"
        )}
        target = SimpleNamespace(name=query["id"], **attributes)
        try:
            retrieval = retriever.retrieve(target, vector, embedding_space=retriever.store.embedding_space)
            ranked, stages = retrieval.ranked_cards, retrieval.stages
        except NoCompatibleExperience as error:
            ranked, stages = (), {"reason": str(error)}
        visual_ranked, visual_stages = visual_baseline(target, vector, records)
        haa = [by_id[row["card_id"]] for row in ranked]
        visual = [by_id[row["card_id"]] for row in visual_ranked]
        results.append({
            "id": target.name, "query_image_sha256": query["sha256"],
            "query_image": {key: query[key] for key in ("rgb", "sha256", "origin")},
            "query_attributes": attributes, "attribute_source": "provided_image_manifest",
            "visual_embedding": vector.tolist(),
            "HAA-RAG": {"ranked_ids": [row["id"] for row in haa], "rankings": ranked,
                        "stages": stages, **metrics(haa, query["affordance_type"])},
            "CLIP-Only": {"ranked_ids": [row["id"] for row in visual], "rankings": visual_ranked,
                          "stages": visual_stages, **metrics(visual, query["affordance_type"])},
        })
    return results


def dependency_versions():
    versions = {"python": platform.python_version()}
    for package in ("numpy", "Pillow", "torch", "transformers"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-bank", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "clip-vit-large-patch14")
    parser.add_argument("--device", default="cpu", help="CLIP device, for example cpu or cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if not args.check_inputs and not args.output:
        parser.error("A new output path is required for evaluation.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.output and args.output.exists():
        parser.error("The output path already exists; choose a new file.")
    historical = read_json(args.historical_bank)
    manifest = read_json(args.images)
    base = args.images.resolve().parent
    references, queries, bank_paths, query_paths = validate_inputs(historical, manifest, base)
    print("Verified image bytes and metadata for 116 analytical records and 12 queries.")
    if args.check_inputs:
        return
    encoder = CLIPVisualEncoder(args.model, device=args.device)
    vectors = image_features(encoder, bank_paths, args.batch_size)
    query_vectors = image_features(encoder, query_paths, args.batch_size)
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
    results = evaluate_queries(retriever, queries, query_vectors)
    names = ("HAA-RAG", "CLIP-Only")
    summary = {group: {metric: float(np.mean([row[group][metric] for row in results]))
                       for metric in ("P@1", "P@3", "MRR", "MRR@3", "affordance_match")} for group in names}
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump({"scope": "new retrieval reconstruction on the supplied image set",
                   "created_at_utc": datetime.now(timezone.utc).isoformat(),
                   "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "runtime": dependency_versions(),
                   "encoder": {"model_id": encoder.model_id, "model_path": str(args.model),
                               "device": args.device, "batch_size": args.batch_size, "dimension": 768,
                               "normalized": True, "embedding_space": encoder.embedding_space,
                               "preprocessing": encoder.processor.to_dict(),
                               "model_config": encoder.model.config.to_dict()},
                   "protocol": {"section": "III-A", "category_top_k": 30, "output_top_k": 3,
                                "affordance_threshold": .3, "affordance_weights": [.5, .2, .15, .15],
                                "fusion_weights": {"category": .2, "affordance": .4, "visual": .4},
                                "failed_example_score_multiplier": .7,
                                "query_attribute_source": "provided_image_manifest",
                                "experience_outcomes": "historical analytical labels"},
                   "metric_definitions": {
                       "P@1": "first result matches query affordance type",
                       "P@3": "number of matching affordance types in top 3 divided by 3",
                       "MRR@3": "reciprocal first rank with matching affordance AND success label, cutoff 3",
                       "MRR": "compatibility alias of MRR@3; manuscript does not specify relevance or cutoff",
                       "affordance_match": "matching affordance types divided by returned count, cutoff 3",
                       "aggregation": "unweighted mean over 12 queries", "ranking_cutoff": 3},
                   "reference_images": [
                       {"exp_id": row["exp_id"], "object_name": row["object_name"],
                        "visual_embedding": feature.tolist(),
                        **{key: references[row["exp_id"]][key] for key in
                           ("rgb", "sha256", "origin", "superclass")}}
                       for row, feature in zip(historical, vectors)],
                   "image_manifest_sha256": hashlib.sha256(args.images.read_bytes()).hexdigest(),
                   "source_bank_sha256": hashlib.sha256(args.historical_bank.read_bytes()).hexdigest(),
                   "embedding_space": store.embedding_space, "num_queries": len(results),
                   "kb_size": len(historical), "summary": summary, "queries": results}, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
