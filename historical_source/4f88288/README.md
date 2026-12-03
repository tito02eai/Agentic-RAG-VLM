# Agentic RAG-VLM

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-IROS%202026-green.svg)](paper/main.pdf)

**Agentic RAG-VLM: Affordance-Aware Retrieval-Augmented Generation with Self-Reflective Planning for Robotic Grasping**

---

## 📋 Overview

This repository contains the official implementation of **Agentic RAG-VLM**, a unified framework for robotic grasping that bridges semantic understanding and physical manipulation by integrating **Retrieval-Augmented Generation (RAG)** with **Vision-Language Models (VLMs)** and **self-reflective agentic planning**.

<p align="center">
  <img src="paper/figures/fig.1.png"" alt="System Overview" width="900"/>
</p>

### 🔥 Key Contributions

1. **Hierarchical Affordance-Aware RAG (HAA-RAG)**: A three-level retrieval pipeline that encodes 4D affordance descriptors (type, material, fragility, region) and retrieves grasp strategies by functional affordance compatibility rather than visual appearance.

2. **Scene Graph Constraint Reasoner**: Constructs spatial relationship graphs from VLM perception and translates manipulation constraints into concrete grasp parameter adjustments.

3. **Agentic Self-Reflective Pipeline**: Structured failure diagnosis with 14-type taxonomy and three-level adaptive retry for closed-loop grasp refinement.

### 📊 Main Results

| Task Type | Description | Success Rate |
|-----------|-------------|--------------|
| **Single Grasp (SG)** | Pick one target from clutter | **91.7%** |
| **Interactive Task (IT)** | Multi-step with spatial constraints | **64.2%** |
| **Long-Horizon (LH)** | Sequential table clearing | **66.7%** |
| **Overall** | Weighted average | **78.3%** |

**Improvement over VLM-only baseline: +53.3%**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  User Input: Natural Language + RGB-D Image                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  HAA-RAG: Hierarchical Affordance-Aware Retrieval          │
│  L1: Category Filter → L2: Affordance Match → L3: Visual   │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Scene Graph Constraint Reasoner                            │
│  Build Graph → Infer Constraints → Adjust Parameters       │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Agentic Self-Reflective Planning (ReAct Loop)             │
│  Thought → Action → Observation → Reflection → Retry       │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│  Grasp Execution: 6-DOF Pose + Force Control               │
└─────────────────────────────────────────────────────────────┘
```

---

## 📦 Installation

### Prerequisites

- **Python** >= 3.10
- **CUDA** >= 12.0
- **PyTorch** >= 2.0
- **GPU**: NVIDIA GPU with 24GB+ VRAM (RTX 3090/4090 or A100 recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/Tito-11/Agentic-RAG-VLM.git
cd Agentic-RAG-VLM

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r robot_grasp_rag/requirements.txt

# Download model weights
# Qwen3-VL-8B: https://huggingface.co/Qwen/Qwen3-VL-8B
# Place under models/Qwen3-VL-8B/
```

### Configuration

Edit `robot_grasp_rag/config/config.yaml`:

```yaml
vlm:
  model_path: "/path/to/your/Qwen3-VL-8B"
  quantization: "bitsandbytes"  # bitsandbytes | gptq | awq | none
  kv_cache_dtype: "fp8"
  
embedding:
  vision:
    model: "ViT-L-14"
    pretrained: "openai"
  text:
    model: "BAAI/bge-large-zh-v1.5"

vector_store:
  type: "chromadb"
  persist_directory: "./data/chroma_db"
  retrieval:
    top_k: 5
```

---

## 🚀 Quick Start

### 1. Build Knowledge Base

```bash
python robot_grasp_rag/scripts/build_knowledge_base.py \
  --output-dir ./data \
  --collection grasp_experiences
```

This will:
- Create 116 grasp experiences in the knowledge base
- Generate sample images for each object
- Build ChromaDB vector index with dual-modality embeddings

### 2. Run Demo

```bash
python robot_grasp_rag/scripts/demo_grasp.py \
  --image data/test_image.png \
  --query "Pick up the red ceramic cup" \
  --verbose
```

### 3. Run Full Experiments

```bash
python run_full_experiments.py \
  --config robot_grasp_rag/config/config.yaml \
  --output-dir results/iros2026
```

This will run:
- Main benchmark (12 tasks, 360 trials)
- Ablation studies (6 configurations)
- OOD generalization tests
- Statistical significance tests

---

## 📚 Usage

### Individual Components

#### HAA-RAG Retrieval

```python
from robot_grasp_rag.core.affordance_rag import HierarchicalAffordanceAwareRAG

# Initialize
haa_rag = HierarchicalAffordanceAwareRAG(
    vector_store=vector_store,
    embedding_model=embedding_model,
    vlm_engine=vlm_engine,
)

# Retrieve
results = haa_rag.retrieve_and_build_context(
    query_image=image,
    query_text="Pick up the ceramic mug",
)

print(f"Retrieved {len(results['retrieved_results'])} experiences")
print(f"Top match: {results['retrieved_results'][0].object_name}")
```

#### Scene Graph Reasoning

```python
from robot_grasp_rag.core.scene_graph_rag import SceneGraphRAG

# Initialize
scene_rag = SceneGraphRAG(vlm_client=vlm_engine)

# Build scene graph and infer constraints
context = scene_rag.retrieve_and_build_context(
    query_image=scene_image,
    query_text="Pick up the cup near the vase",
)

print(f"Constraints: {context['constraints']}")
# Output:
# [
#   {"type": "collision", "source": "vase", "severity": "warning"},
#   {"type": "content", "source": "water", "severity": "critical"}
# ]
```

#### Agentic Planning

```python
from robot_grasp_rag.agent.agentic_grasp import AgenticGraspAgent, AgenticGraspConfig

# Configure
config = AgenticGraspConfig(
    max_react_steps=6,
    max_retry_attempts=3,
    auto_learn=True,
    verbose=True,
)

# Initialize agent
agent = AgenticGraspAgent(
    vlm_engine=vlm_engine,
    retriever=retriever,
    config=config,
)

# Plan and execute
result = agent.plan_and_execute(
    task="Pick up the cup",
    object_name="ceramic mug",
    object_category="cup",
    scene_image=scene_image,
    execute_fn=grasp_executor.execute,
)

print(f"Success: {result.final_success}")
print(f"Attempts: {result.total_attempts}")
print(f"Lessons: {result.lessons_learned}")
```

### Run Specific Experiments

```bash
# Ablation study
python robot_grasp_rag/scripts/ablation_study.py

# SOTA comparison
python robot_grasp_rag/scripts/benchmark.py

# OOD generalization
python robot_grasp_rag/scripts/scene_robustness_experiment.py

# Agentic pipeline ablation
python robot_grasp_rag/scripts/full_agentic_ablation.py

# Retrieval efficiency
python robot_grasp_rag/scripts/rag_retrieval_efficiency.py
```

---

## 📊 Experimental Results

### Component Analysis (Table I)

| Configuration | SG | IT | LH | Overall | Δ |
|--------------|-----|-----|-----|---------|-----|
| **Full System** | **91.7** | **64.2** | **66.7** | **78.3** | - |
| w/o Recovery | 63.3 | 33.3 | 23.3 | 46.7 | **-31.6** |
| w/o Episodic Memory | 91.7 | 64.2 | 55.0 | 76.4 | -1.9 |
| w/o Scene Graph | 91.7 | 25.0 | 66.7 | 65.3 | -13.0 |
| w/o HAA-RAG | 50.0 | 0.0 | 0.0 | 25.0 | **-53.3** |
| VLM-Only | 50.0 | 0.0 | 0.0 | 25.0 | -53.3 |

### Recovery Mechanism (Table II)

| Task Type | Full | w/o Recovery | Improvement | Time Overhead |
|-----------|------|--------------|-------------|---------------|
| Single Grasp | 91.7% | 63.3% | **+28.4%** | +0.6s |
| Interactive | 64.2% | 33.3% | **+30.9%** | +1.0s |
| Long-Horizon | 66.7% | 23.3% | **+43.4%** | +3.3s |

### Retrieval Quality (Table III)

| Method | P@1 | P@3 | MRR | Affordance Match |
|--------|-----|-----|-----|------------------|
| **HAA-RAG (ours)** | **91.7%** | **91.7%** | **0.917** | **91.7%** |
| CLIP-Only | 66.7% | 66.7% | 0.729 | 63.3% |
| **Improvement** | **+25.0%** | **+25.0%** | **+0.188** | **+28.4%** |

Detailed results available in [`results/iros2026/`](results/iros2026/).

---

## 🗂️ Project Structure

```
Agentic-RAG-VLM/
├── robot_grasp_rag/          # Core framework
│   ├── agent/                # Agentic planning & self-reflection
│   │   ├── __init__.py
│   │   ├── agentic_grasp.py          # Main agent implementation
│   │   ├── grasp_agent.py            # Grasp-specific agent
│   │   ├── react_engine.py           # ReAct planning loop
│   │   ├── reflection.py             # Failure reflection module
│   │   ├── retry_strategy.py         # Adaptive retry policy
│   │   ├── experience_learner.py     # Experience learning
│   │   └── prompts.py                # Prompt templates
│   ├── core/                 # RAG engine & VLM integration
│   │   ├── __init__.py
│   │   ├── affordance_rag.py         # HAA-RAG implementation
│   │   ├── scene_graph_rag.py        # Scene graph reasoning
│   │   ├── unified_agentic_rag.py    # Unified pipeline
│   │   ├── unified_retriever.py      # Unified retriever
│   │   ├── vlm_engine.py             # VLM interface (Qwen3-VL)
│   │   ├── embedding.py              # Dual-modality embeddings
│   │   ├── retriever.py              # Base retriever
│   │   ├── context_builder.py        # Context construction
│   │   └── multimodal_rag.py         # Multimodal RAG
│   ├── simulation/           # Simulation environment & evaluation
│   │   ├── __init__.py
│   │   ├── pybullet_env.py           # PyBullet simulation
│   │   ├── grasp_executor.py         # Grasp execution
│   │   ├── evaluator.py              # Grasp quality evaluator
│   │   ├── ood_generalization.py     # OOD tests
│   │   ├── scene_generator.py        # Scene generation
│   │   ├── rag_integration.py        # RAG integration
│   │   └── realistic_benchmark.py    # Realistic benchmark
│   ├── knowledge_base/       # Vector store & grasp memory
│   │   ├── __init__.py
│   │   ├── schema.py                 # Data schemas
│   │   ├── vector_store.py           # ChromaDB wrapper
│   │   └── grasp_memory.py           # Episodic memory
│   ├── utils/                # Utilities
│   │   ├── __init__.py
│   │   ├── pose_utils.py             # Pose visualization
│   │   └── visualization.py          # Visualization tools
│   ├── config/
│   │   └── config.yaml               # System configuration
│   ├── scripts/              # Experiment & benchmark scripts
│   │   ├── build_knowledge_base.py   # Build KB
│   │   ├── demo_grasp.py             # Demo
│   │   ├── benchmark.py              # SOTA comparison
│   │   ├── ablation_study.py         # Ablation
│   │   ├── full_agentic_ablation.py  # Agentic ablation
│   │   ├── scene_robustness_experiment.py  # OOD
│   │   └── ... (more experiment scripts)
│   ├── data/                 # Test data & KB metadata
│   │   ├── knowledge_base_meta.json
│   │   └── test_image.png
│   ├── README.md
│   └── requirements.txt
├── quantization/             # VLM quantization tools
│   ├── quantize_autoround.py
│   ├── benchmark_quantized.py
│   └── ...
├── run_full_experiments.py   # Full experiment suite
├── results/                  # Experiment results
│   └── iros2026/
│       ├── tables/           # LaTeX tables
│       ├── *.json            # Raw results
│       └── ...
├── paper/                    # LaTeX source (IROS 2026)
│   ├── main.tex
│   ├── references.bib
│   ├── figures/
│   └── ...
├── LICENSE
├── .gitignore
└── README.md
```

---

## 🧠 Model Details

### VLM Configuration

- **Base Model**: Qwen3-VL-8B
- **Quantization**: INT4 (BitsAndBytes) + FP8 KV Cache
- **Inference Speed**: 155.5 tokens/s (1.78× speedup over FP16)
- **GPU Memory**: ~16GB (INT4) vs ~32GB (FP16)

### Embedding Models

- **Vision**: CLIP ViT-L/14 (768-dim)
- **Text**: BGE-large-zh-v1.5 (1024-dim)

### Knowledge Base

- **Size**: 116 grasp experiences
- **Categories**: 10 (cup, bottle, tool, food, electronics, etc.)
- **Affordance Types**: 8 (handle, body, edge, pinchable, etc.)
- **Storage**: ~250MB (vector index + images)

---

## 🔧 Quantization

We provide tools for efficient VLM deployment:

```bash
# INT4 quantization with AutoRound
python quantization/quantize_autoround.py \
  --model_path /path/to/Qwen3-VL-8B \
  --output_dir /path/to/quantized_model

# Benchmark quantized models
python quantization/benchmark_quantized.py \
  --model_path /path/to/quantized_model

# Inference with BitsAndBytes
python quantization/inference_vllm_bnb.py
```

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{agentic-rag-vlm2026,
  title={Agentic RAG-VLM: Affordance-Aware Retrieval-Augmented Generation with Self-Reflective Planning for Robotic Grasping},
  author={Anonymous},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2026}
}
```

---

## 🎓 Related Resources

- **Paper**: [arXiv preprint](https://arxiv.org/) (coming soon)
- **Video**: [Project website](https://your-website.com) (coming soon)
- **Dataset**: [Grasp experience dataset](https://huggingface.co/datasets/) (coming soon)

---

## 🤝 Contributing

We welcome contributions! Please feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📧 Contact

For questions or collaborations, please contact:
- **Email**: https://github.com/tito02eai
- **Website**: https://your-website.com

---

## 📄 License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- **VLM**: [Qwen3-VL](https://github.com/QwenLM/Qwen-VL) by Alibaba Cloud
- **vLLM**: [vLLM](https://github.com/vllm-project/vllm) for efficient inference
- **ChromaDB**: [Chroma](https://github.com/chroma-core/chroma) for vector storage
- **PyBullet**: [PyBullet](https://pybullet.org/) for physics simulation

---

## 📈 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Tito-11/Agentic-RAG-VLM&type=Date)](https://star-history.com/#Tito-11/Agentic-RAG-VLM&Date)

---

<div align="center">

**If you find this project helpful, please give it a ⭐!**

[Back to Top](#agentic-rag-vlm)

</div>
