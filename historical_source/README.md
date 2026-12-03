# Historical Agentic RAG-VLM experiment source

This snapshot was recovered from Git commit `4f8828876cc325d312a652bc48b4554cc3d3820b` (2026-04-14). It contains the historical experiment implementation, configuration, dependencies, results and supporting files. The former anonymous mirror points to a separate commit whose files were unavailable for comparison.

```text
historical_source/
├── README.md
├── SHA256SUMS
└── 4f88288/
    ├── run_full_experiments.py   Historical analytical-simulation experiment entry
    ├── quickstart.py            Historical quick-start entry
    ├── robot_grasp_rag/         Agent, retrieval, scene graph, simulation and utilities
    │   ├── config/              Experiment configuration
    │   ├── data/                Knowledge-base metadata and test image
    │   ├── scripts/             Benchmarks, ablations and supporting scripts
    │   └── requirements.txt     Declared Python dependencies
    ├── quantization/            Model quantization and inference scripts
    ├── results/                 IROS experiment JSON, table files and quantization output
    ├── README.md                Original project documentation with contact details adjusted
    └── LICENSE                  Historical license
```

The 103 archived files retain their relative paths. The public copy replaces the personal email in the historical README with a GitHub profile link. The other 102 files match the recovered archive byte for byte. `SHA256SUMS` lists the file digests for this public copy.

The archived per-trial data support recalculation of the seven Table II configurations. The analytical runner implements the `VLM-Only` branch with fixed grasp parameters. The 116-entry knowledge base contents, Qwen invocation traces for Table II, trained model weights and original environment snapshot were unavailable in the recovered revision. Dependency declarations and configuration files are included.

The main repository contains the current implementation. The [historical results index](../results/iros2026) maps the saved JSON files to the associated experiments. The historical code and results were archived as retrieved. No new experiment runs were used for this archive.

Read the [IROS 2026 paper](https://arxiv.org/abs/2606.31200).

## Supplemental materials

See the [LAMA-VLM supplemental archive](lama-vlm-recovery/) for the recovered working tree, prototype Chroma databases and separately labelled experiment batches. The [IROS verification directory](../reproducibility/iros2026/) contains the checks against this historical snapshot.
