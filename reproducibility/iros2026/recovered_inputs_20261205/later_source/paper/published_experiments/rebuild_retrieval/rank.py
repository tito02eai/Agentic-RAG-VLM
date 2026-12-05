"""Rank the frozen Panda experiences with actual CLIP and reproduce the metrics offline."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from agentic_rag_vlm.experience import ExperienceStore, atomic_json
from agentic_rag_vlm.retrieval import HAARetriever, NoCompatibleExperience
from agentic_rag_vlm.visual import CLIPVisualEncoder

METHODS = ("HAA", "CLIP", "CLIP+outcome")
FIELDS = ("category", "superclass", "material", "fragility", "region")
DOMAIN = "new_panda_table_iv_proxy_retention"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_trial_grid(d):
    frozen = read(d/"frozen_protocol.json")
    lock = read(d/"label_lock.json")
    for name in ("samples", "trials", "frozen_protocol"):
        require(sha(d/(name+".json")) == lock[name+"_sha256"], f"Changed frozen evidence: {name}")
    require(frozen["protocol_sha256"] == sha(HERE/"protocol.json")
            and all(sha(HERE/name) == h for name, h in frozen["source_sha256"].items()),
            "Protocol or source differs from frozen run")
    config = frozen["protocol"]
    specs = {obj["id"]: obj for obj in config["objects"]}
    samples, trials = read(d/"samples.json"), read(d/"trials.json")
    expected = {f"{obj}/{split}" for obj in specs for split in config["variants"]}
    require(set(samples) == expected and set(trials) == {f"{s}/{k}" for s in expected for k in config["skills"]},
            "Missing or extra trial in the frozen exhaustive grid")
    for key, row in trials.items():
        sample, skill = key.rsplit("/", 1)
        require((row["sample_id"], row["skill"]) == (sample, skill), f"Wrong trial binding: {key}")
        hold = row["hold"]
        rule = config["retention"]
        run = best = 0
        for _, dz, dual in hold:
            run = run+1 if dual and dz >= rule["minimum_final_object_rise_m"] else 0
            best = max(best, run)
        phases_pass = set(row["phases"]) == {"approach", "descend", "close", "lift"} and all(
            r["status"] == "completed" and r["residual_m"] <= rule["max_pick_tcp_residual_m"]
            for r in row["phases"].values())
        require(bool(hold) == phases_pass and (not hold or len(hold) == rule["hold_steps"]),
                f"Phase/hold mismatch: {key}")
        require(row["physical_success"] == (phases_pass and run > 0
                 and best >= rule["minimum_consecutive_bilateral_hold_steps"]), f"Label mismatch: {key}")
    relevant = {s: [k for k in config["skills"] if trials[f"{s}/{k}"]["physical_success"]]
                for s in samples if samples[s]["split"] == "query"}
    require(relevant == lock["relevant_skills"], "Query labels do not agree with trial traces")
    paths = []
    seen_hashes = set()
    for name, row in samples.items():
        require(name == row["spec"]+"/"+row["split"], f"Wrong image binding: {name}")
        file = (d/row["image"]).resolve()
        h = sha(file)
        require(file.is_relative_to(d.resolve()) and h == row["image_sha256"] and h not in seen_hashes,
                f"Changed, duplicate, or external image: {name}")
        seen_hashes.add(h)
        paths.append(file)
    return config, specs, samples, trials, relevant, paths


def cosine(a, b):
    return float(np.clip(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)), -1, 1))


def metrics(ranks, n):
    return dict(queries=n, top1_hits=sum(r == 1 for r in ranks), hit_at3_count=sum(0 < r <= 3 for r in ranks),
                p_at1=sum(r == 1 for r in ranks)/n if n else None,
                hit_at3=sum(0 < r <= 3 for r in ranks)/n if n else None,
                mrr=math.fsum(1/r for r in ranks if r)/n if n else None)


def score(d, metadata):
    config, specs, samples, trials, relevant, _ = load_trial_grid(d)
    require(metadata["samples_sha256"] == sha(d/"samples.json") and
            metadata["label_lock_sha256"] == sha(d/"label_lock.json"), "CLIP evidence does not bind to inputs")
    require(metadata["embedding_space"].startswith(config["retrieval"]["clip"]+"@sha256:"),
            "Unexpected CLIP identity")
    vectors = {k: np.asarray(v, dtype=float) for k, v in metadata["vectors"].items()}
    require(set(vectors) == set(samples) and all(v.shape == (768,) and np.isfinite(v).all()
             and abs(np.linalg.norm(v)-1) < 1e-4 for v in vectors.values()), "Invalid feature batch")
    store = ExperienceStore(embedding_space=metadata["embedding_space"], domain=DOMAIN)
    freeze_hash = sha(d/"trials.json")
    for key, trial in trials.items():
        name, skill_name = trial["sample_id"], trial["skill"]
        if samples[name]["split"] == "query":
            continue
        obj = specs[samples[name]["spec"]]
        k = hashlib.sha256((config["protocol"]+"/"+key).encode()).hexdigest()[:12]+":"+key
        store.add(dict(id=k, **{f: obj[f] for f in FIELDS}, affordance_type=obj["type"],
                       strategy=dict(id=skill_name, **config["skills"][skill_name], synergy="power",
                                     approach="top", aperture_m=config["full_aperture_m"],
                                     force_n=config["force_limit_n_per_finger"]),
                       outcome=int(trial["physical_success"]), visual_embedding=vectors[name].tolist(),
                       provenance=dict(domain=DOMAIN, source_episode=key, evidence_kind="panda_lift_and_hold",
                                       observation_image=samples[name]["image"], image_sha256=samples[name]["image_sha256"],
                                       source_result_path="trials.json", source_result_sha256=freeze_hash,
                                       label_scope="lift_retention_only")))
    records = store.records
    retriever = HAARetriever(store)
    ranks = {}
    settings = config["retrieval"]
    wa, wm, wf, wr = settings["affordance_weights"]
    wc, wg, wv = settings["fusion_weights"]
    for name, labels in relevant.items():
        spec = specs[samples[name]["spec"]]
        gate = [(settings["category_gate_exact"] if rec["category"] == spec["category"]
                 else settings["category_gate_same_superclass"], rec)
                for rec in records if rec["category"] == spec["category"] or rec["superclass"] == spec["superclass"]]
        gate = sorted(gate, key=lambda v: (-v[0], v[1]["id"]))[:settings["k1"]]
        candidates = {}
        for category, rec in gate:
            aff = (wa*(spec["type"] == rec["affordance_type"]) + wm*(spec["material"] == rec["material"])
                   + wf*(1-abs(spec["fragility"]-rec["fragility"])) + wr*(spec["region"] == rec["region"]))
            visual = cosine(vectors[name], np.asarray(rec["visual_embedding"]))
            prior = 1.0 if rec["outcome"] else settings["failure_score_multiplier"]
            candidates[rec["id"]] = dict(visual=visual, category=category, affordance=aff, source_outcome=rec["outcome"],
                                         skill=rec["strategy"]["id"], **{
                "HAA": (wc*category + wg*aff + wv*visual)*prior if aff >= settings["affordance_threshold"] else None,
                "CLIP": visual,
                "CLIP+outcome": visual*prior,
            })
        orders = {m: sorted((k for k, v in candidates.items() if v[m] is not None),
                            key=lambda k: (-candidates[k][m], k)) for m in METHODS}
        target = SimpleNamespace(name=name, **{f: spec[f] for f in FIELDS}, affordance_type=spec["type"])
        try:
            got = retriever.retrieve(target, vectors[name], embedding_space=store.embedding_space)
            actual = [card["card_id"] for card in got.ranked_cards]
        except NoCompatibleExperience:
            actual = []
        require(actual == orders["HAA"][:settings["k"]], f"HAA replay disagrees with public implementation: {name}")
        first = {m: next((i for i, k in enumerate(order, 1) if candidates[k]["skill"] in labels), 0)
                 for m, order in orders.items()}
        ranks[name] = dict(relevant_skills=labels, candidates=candidates, orders=orders, first_relevant_rank=first)
    eligible = [r for r in ranks.values() if r["relevant_skills"]]
    all_rows = list(ranks.values())
    def metric_rows(rows):
        return {m: metrics([r["first_relevant_rank"][m] for r in rows], len(rows)) for m in METHODS}
    compared = Counter()
    for row in all_rows:
        ha, cl = (row["first_relevant_rank"][m] == 1 for m in ("HAA", "CLIP"))
        compared[("both_hit" if ha and cl else "only_HAA" if ha else "only_CLIP" if cl else "neither_hit")] += 1
    return store, dict(evidence_kind="new_table_iv_style_experiment_not_original_replication",
        completed_physical_sim_attempts=len(trials), cards=len(records), bank_retention_passes=sum(r["outcome"] for r in records),
        independent_query_assets=len(all_rows), queries_without_relevant_skill=len(all_rows)-len(eligible),
        metric_note="Hit@3 is at least one transferable card in the first three, not asserted equivalent to original P@3.",
        metrics_all_queries=metric_rows(all_rows), metrics_eligible_queries=metric_rows(eligible),
        haa_clip_paired_top1={key: compared[key] for key in ("both_hit", "only_HAA", "only_CLIP", "neither_hit")},
        row_details=ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip", type=Path, help="Local official CLIP ViT-L/14 weights")
    mode.add_argument("--verify-only", action="store_true", help="Recompute from saved features and physics, without loading models")
    args = parser.parse_args()
    d = args.output
    f = d/"clip_features.json"
    if args.verify_only:
        store, result = score(d, read(f))
        require(result == read(d/"results.json"), "Recorded rankings or summary mismatch")
        require(store.records == ExperienceStore.load(d/"experience.json").records, "Experience store mismatch")
        print("Verified saved CLIP features, experience, physical labels, full orders and metrics.")
    else:
        if any((d/name).exists() for name in ("clip_features.json", "results.json", "experience.json")):
            parser.error("Use a fresh output directory with frozen trials")
        _, _, samples, _, _, paths = load_trial_grid(d)
        import torch
        torch.set_num_threads(2)
        clip = CLIPVisualEncoder(args.clip, device="cpu")
        features = np.concatenate([clip.encode(paths[i:i+6]) for i in range(0, len(paths), 6)])
        data = dict(embedding_space=clip.embedding_space, samples_sha256=sha(d/"samples.json"),
                    label_lock_sha256=sha(d/"label_lock.json"), torch_version=version("torch"),
                    transformers_version=version("transformers"), device="cpu",
                    vectors={k: vector.tolist() for k, vector in zip(samples, features, strict=True)})
        store, result = score(d, data)
        atomic_json(f, data)
        store.save(d/"experience.json")
        atomic_json(d/"results.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "row_details"}, indent=2))


if __name__ == "__main__":
    main()
