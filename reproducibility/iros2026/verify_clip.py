from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from agentic_rag_vlm.experience import ExperienceStore
from agentic_rag_vlm.retrieval import HAARetriever
from agentic_rag_vlm.visual import CLIPVisualEncoder


def main():
    parser = argparse.ArgumentParser(description="Check the preserved CLIP-backed YAM example with the pinned encoder.")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "clip-vit-large-patch14")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archived-vectors", action="store_true")
    args = parser.parse_args()
    bank = ROOT.parents[1] / "knowledge_base" / "yam_observed_clip.json"
    store = ExperienceStore.load(bank)
    store.validate_sources(bank.parent)
    encoder = None
    if not args.archived_vectors:
        import torch
        torch.set_num_threads(4)
        encoder = CLIPVisualEncoder(args.model, device="cpu")
        if encoder.embedding_space != store.embedding_space:
            raise ValueError("The model fingerprint differs from the one used for the archived bank.")
    cases = []
    for record in store.records[:2]:
        provenance = record["provenance"]
        image = bank.parent / provenance["observation_image"]
        computed = encoder.encode([image])[0] if encoder else np.asarray(record["visual_embedding"])
        if computed.shape != (768,) or not np.isfinite(computed).all():
            raise ValueError("Invalid encoded feature.")
        old = np.asarray(record["visual_embedding"], dtype=float)
        cosine = float(computed @ old / (np.linalg.norm(computed) * np.linalg.norm(old))) if encoder else None
        query = SimpleNamespace(name=record["id"], **{key: record[key] for key in (
            "category", "superclass", "affordance_type", "material", "fragility", "region"
        )})
        ranking = HAARetriever(store).retrieve(query, computed, embedding_space=store.embedding_space)
        cases.append({"image": provenance["observation_image"], "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                      "embedding_shape": list(computed.shape), "cosine_to_archived": cosine, "retrieval": ranking.to_dict()})
    result = {"scope": "YAM archived-image encoder and retrieval check; same-source queries", "model": store.embedding_space, "new_encoder_inference": encoder is not None,
              "bank_entries": len(store.records), "cases": cases}
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("Verified CLIP outputs:", [(x["embedding_shape"], x["cosine_to_archived"]) for x in cases])


if __name__ == "__main__":
    main()
