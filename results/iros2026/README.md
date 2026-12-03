# Agentic RAG-VLM | Historical IROS 2026 experiment results

This directory preserves the 16 JSON files from `results/iros2026/` in the recovered historical Git snapshot `4f8828876cc325d312a652bc48b4554cc3d3820b` (2026-04-14). The JSON files retain their original names and bytes. `SHA256SUMS` lists the SHA-256 digest of each JSON file.

## Directory layout

```text
results/iros2026/
├── README.md                       Source revision, verification scope and interpretation
├── SHA256SUMS                      SHA-256 checksums for the 16 JSON files
├── ablation_results.json           Per-trial records for 7 configurations × 360 trials
├── statistical_results.json        Five repeated runs and statistical comparisons
├── recovery_effectiveness.json     Recovery outcomes and execution time
├── retrieval_results.json          Retrieval metrics on 12 object queries
├── scene_graph_results.json        Scene graph and spatial constraint analysis
├── ood_results.json                In-distribution and out-of-distribution results
├── sota_results.json               Historical comparison output
└── all_results_*.json              Nine dated manifests listing experiments and notes
```

The repository's implementation is in [`agentic_rag_vlm/`](../../agentic_rag_vlm), runnable examples and utilities are in [`scripts/`](../../scripts), and the paper materials are in [`paper/`](../../paper). For external baselines in comparison files, use the original experiment documentation to establish provenance.

## Verification scope

Recounting the preserved Table II trials gives 282/360 (78.3%) for `Full System` and 90/360 (25.0%) for `VLM-Only`. The three task-category rates and the overall rate for each of the seven configurations match the published table.

These records cover historical analytical-simulation experiments. In the recovered analytical runner, the branch named `VLM-Only` uses fixed grasp parameters. Model-call logs linking Qwen3-VL-8B to the archived Table II trials were unavailable. The formerly submitted anonymous mirror references a different Git revision, whose files were unavailable for comparison.

Read the [Agentic RAG-VLM: Affordance-Aware Retrieval-Augmented Generation with Self-Reflective Planning for Robotic Grasping](https://arxiv.org/abs/2606.31200).
