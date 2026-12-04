# Agentic RAG-VLM 项目总结

## 📌 项目概述

**Agentic RAG-VLM** 是一个统一的机器人抓取框架，通过整合 **Retrieval-Augmented Generation (RAG)** 与 **Vision-Language Models (VLMs)** 以及 **自反思 Agent 规划**，桥接语义理解和物理操作。

**论文投稿**: IROS 2026

---

## 🎯 核心创新

### 1. Hierarchical Affordance-Aware RAG (HAA-RAG)

**问题**: 传统 RAG 基于视觉相似性检索，忽略功能可供性。

**解决方案**: 三层检索流水线
- **L1: Category Filter** - 按物体类别粗筛
- **L2: Affordance Match** - 按 4D 可供性描述符匹配
  - Affordance Type (8 类)
  - Material
  - Fragility
  - Graspable Region
- **L3: Visual Re-ranking** - 视觉特征重排序

**效果**: P@1 从 66.7% 提升至 **91.7%** (+25.0%)

### 2. Scene Graph Constraint Reasoner

**问题**: 复杂场景中空间约束影响抓取成功率。

**解决方案**: 
- 构建场景图（16 种空间关系）
- 推断 4 类约束：
  - Content Preservation (critical)
  - Collision Avoidance (warning)
  - Support Requirement (critical)
  - Occlusion Handling (warning)
- 转换为抓取参数调整

**效果**: Interactive Task 从 25.0% 提升至 **64.2%** (+39.2%)

### 3. Agentic Self-Reflective Pipeline

**问题**: 开环执行无法应对不确定性。

**解决方案**:
- **ReAct 规划循环** (Thought→Action→Observation)
- **14 类失败分类体系**
  - Pre-contact (3 类): planning_timeout, no_valid_pose, unreachable
  - Contact (3 类): collision, slip, drop
  - Post-grasp (4 类): width_mismatch, force_damage, deformation, unstable
  - Task-level (4 类): wrong_object, constraint_violation, timeout, unknown
- **三级自适应重试**
  - L1: 参数微调 (力度、宽度、高度)
  - L2: 方法切换 (pinch→wrap, top→side)
  - L3: 策略重构 (重新规划)
- **情景记忆** - 跨任务迁移成功经验

**效果**: 整体成功率从 46.7% 提升至 **78.3%** (+31.6%)

---

## 📊 实验结果

### 主要基准测试

| 任务类型 | 描述 | 成功率 |
|---------|------|--------|
| **Single Grasp (SG)** | 从杂乱场景中抓取单个目标 | **91.7%** |
| **Interactive Task (IT)** | 多步骤 + 空间约束 | **64.2%** |
| **Long-Horizon (LH)** | 顺序清理桌面 (3 物体) | **66.7%** |
| **Overall** | 加权平均 | **78.3%** |

**vs VLM-only baseline**: +53.3%

### 组件消融实验

| 配置 | SG | IT | LH | Overall | Δ |
|------|-----|-----|-----|---------|-----|
| **Full System** | **91.7** | **64.2** | **66.7** | **78.3** | - |
| w/o Recovery | 63.3 | 33.3 | 23.3 | 46.7 | **-31.6** |
| w/o Episodic Memory | 91.7 | 64.2 | 55.0 | 76.4 | -1.9 |
| w/o Scene Graph | 91.7 | 25.0 | 66.7 | 65.3 | -13.0 |
| w/o HAA-RAG | 50.0 | 0.0 | 0.0 | 25.0 | **-53.3** |
| VLM-Only | 50.0 | 0.0 | 0.0 | 25.0 | -53.3 |

**关键发现**: HAA-RAG 不可或缺，恢复机制次关键

### 恢复机制效果

| 任务类型 | Full | w/o Recovery | 提升 | 时间开销 |
|---------|------|--------------|------|---------|
| Single Grasp | 91.7% | 63.3% | **+28.4%** | +0.6s |
| Interactive | 64.2% | 33.3% | **+30.9%** | +1.0s |
| Long-Horizon | 66.7% | 23.3% | **+43.4%** | +3.3s |

### 检索质量

| 方法 | P@1 | P@3 | MRR | Affordance Match |
|------|-----|-----|-----|------------------|
| **HAA-RAG (ours)** | **91.7%** | **91.7%** | **0.917** | **91.7%** |
| CLIP-Only | 66.7% | 66.7% | 0.729 | 63.3% |
| **提升** | **+25.0%** | **+25.0%** | **+0.188** | **+28.4%** |

---

## 🏗️ 技术架构

### 系统流程

```
用户输入：自然语言 + RGB-D 图像
    ↓
HAA-RAG: 三层可供性感知检索
    ↓
Scene Graph: 场景图构建 + 约束推理
    ↓
Agentic Planning: ReAct 循环 + 自反思
    ↓
Grasp Execution: 6-DOF 位姿 + 力度控制
```

### 核心模块

```
robot_grasp_rag/
├── agent/                # Agent 规划与反思
│   ├── agentic_grasp.py        # 主 Agent
│   ├── react_engine.py         # ReAct 循环
│   ├── reflection.py           # 失败反思
│   └── retry_strategy.py       # 自适应重试
├── core/                 # RAG 引擎与 VLM 集成
│   ├── affordance_rag.py       # HAA-RAG
│   ├── scene_graph_rag.py      # 场景图推理
│   ├── vlm_engine.py           # VLM 接口
│   └── unified_agentic_rag.py  # 统一流水线
├── simulation/           # 仿真环境
│   ├── pybullet_env.py         # PyBullet
│   ├── grasp_executor.py       # 抓取执行
│   └── evaluator.py            # 质量评估
└── knowledge_base/       # 知识库
    ├── vector_store.py         # ChromaDB
    └── grasp_memory.py         # 情景记忆
```

---

## 🔧 实现细节

### VLM 配置

- **Base Model**: Qwen3-VL-8B
- **Quantization**: INT4 (BitsAndBytes) + FP8 KV Cache
- **Inference Speed**: 155.5 tokens/s (1.78× speedup)
- **GPU Memory**: ~16GB (INT4) vs ~32GB (FP16)

### Embedding 模型

- **Vision**: CLIP ViT-L/14 (768-dim)
- **Text**: BGE-large-zh-v1.5 (1024-dim)

### 知识库

- **Size**: 116 条抓取经验
- **Categories**: 10 类 (cup, bottle, tool, food, electronics, etc.)
- **Affordance Types**: 8 类 (handle, body, edge, pinchable, etc.)
- **Storage**: ~250MB (vector index + images)

### 实验设置

- **Simulation**: PyBullet
- **Tasks**: 12 个任务 (4 SG + 4 IT + 4 LH)
- **Trials**: 每个任务 30 次，共 360 次
- **Metrics**: Success Rate, P@1, P@3, MRR, Time

---

## 📁 项目文件结构

```
Agentic-RAG-VLM/
├── README.md                   # 项目说明
├── LICENSE                     # Apache 2.0
├── .gitignore                  # Git 忽略文件
├── run_full_experiments.py     # 完整实验套件
│
├── paper/                      # 论文 LaTeX 源文件
│   ├── main.tex
│   ├── references.bib
│   ├── ieeeconf.cls
│   ├── supplementary.tex
│   ├── IROS_SUBMISSION_GUIDE.md
│   └── figures/
│       ├── fig_system_overview.png
│       ├── fig_haarag_pipeline.tex
│       ├── fig_scene_graph.tex
│       └── ...
│
├── robot_grasp_rag/            # 核心框架
│   ├── agent/                  # Agent 模块
│   ├── core/                   # RAG 引擎
│   ├── simulation/             # 仿真环境
│   ├── knowledge_base/         # 知识库
│   ├── utils/                  # 工具函数
│   ├── config/
│   │   └── config.yaml
│   ├── scripts/                # 实验脚本
│   ├── data/
│   │   ├── knowledge_base_meta.json
│   │   └── test_image.png
│   ├── README.md
│   └── requirements.txt
│
├── quantization/               # VLM 量化工具
│   ├── quantize_autoround.py
│   ├── benchmark_quantized.py
│   └── ...
│
└── results/                    # 实验结果
    └── iros2026/
        ├── tables/             # LaTeX 表格
        │   ├── table_ablation.tex
        │   ├── table_sota.tex
        │   └── ...
        └── *.json              # 原始数据
```

---

## 🚀 快速开始

### 安装

```bash
git clone https://github.com/YOUR_USERNAME/Agentic-RAG-VLM.git
cd Agentic-RAG-VLM

pip install -r robot_grasp_rag/requirements.txt
```

### 构建知识库

```bash
python robot_grasp_rag/scripts/build_knowledge_base.py \
  --output-dir ./data \
  --collection grasp_experiences
```

### 运行 Demo

```bash
python robot_grasp_rag/scripts/demo_grasp.py \
  --image data/test_image.png \
  --query "Pick up the red ceramic cup" \
  --verbose
```

### 运行实验

```bash
python run_full_experiments.py \
  --config robot_grasp_rag/config/config.yaml \
  --output-dir results/iros2026
```

---

## 📝 关键代码示例

### HAA-RAG 检索

```python
from robot_grasp_rag.core.affordance_rag import HierarchicalAffordanceAwareRAG

haa_rag = HierarchicalAffordanceAwareRAG(
    vector_store=vector_store,
    embedding_model=embedding_model,
    vlm_engine=vlm_engine,
)

results = haa_rag.retrieve_and_build_context(
    query_image=image,
    query_text="Pick up the ceramic mug",
)
```

### 场景图推理

```python
from robot_grasp_rag.core.scene_graph_rag import SceneGraphRAG

scene_rag = SceneGraphRAG(vlm_client=vlm_engine)

context = scene_rag.retrieve_and_build_context(
    query_image=scene_image,
    query_text="Pick up the cup near the vase",
)

# 输出约束
# [{"type": "collision", "source": "vase", "severity": "warning"},
#  {"type": "content", "source": "water", "severity": "critical"}]
```

### Agent 规划

```python
from robot_grasp_rag.agent.agentic_grasp import AgenticGraspAgent, AgenticGraspConfig

config = AgenticGraspConfig(
    max_react_steps=6,
    max_retry_attempts=3,
    auto_learn=True,
    verbose=True,
)

agent = AgenticGraspAgent(
    vlm_engine=vlm_engine,
    retriever=retriever,
    config=config,
)

result = agent.plan_and_execute(
    task="Pick up the cup",
    object_name="ceramic mug",
    scene_image=scene_image,
    execute_fn=grasp_executor.execute,
)
```

---

## 🎓 面试亮点

### 技术深度

1. **RAG 创新**: 提出 HAA-RAG，将可供性编码到检索过程
2. **Agent 架构**: 实现 ReAct 循环 + 自反思机制
3. **失败恢复**: 设计 14 类失败分类 + 三级自适应重试
4. **VLM 优化**: INT4 量化 + FP8 KV Cache，1.78× 加速

### 工程能力

1. **完整系统**: 从检索、规划、执行到评估的全流程
2. **仿真环境**: PyBullet 集成，360 次实验验证
3. **模块化设计**: 8 个子模块，高内聚低耦合
4. **实验设计**: 消融实验、SOTA 对比、统计显著性检验

### 研究成果

1. **性能提升**: +53.3% vs VLM-only baseline
2. **恢复机制**: +31.6% 整体提升
3. **检索质量**: P@1 从 66.7% → 91.7%
4. **论文投稿**: IROS 2026 (机器人与自动化顶会)

---

## 💡 扩展方向

### 短期

1. **真实机器人部署**: 从仿真迁移到物理机器人
2. **多模态反馈**: 集成触觉、力觉传感器
3. **在线学习**: 持续从失败中学习
4. **多 Agent 协作**: 多机器人协同操作

### 长期

1. **通用操作 Agent**: 扩展到非抓取任务 (push, pour, open)
2. **语言 grounding**: 更细粒度的语言 - 动作对齐
3. **零样本泛化**: 迁移到未见过的物体类别
4. **人机交互**: 自然语言指令理解与执行

---

## 📧 联系信息

- **GitHub**: https://github.com/YOUR_USERNAME/Agentic-RAG-VLM
- **Email**: your.email@example.com
- **Website**: https://your-website.com

---

## 📄 许可证

Apache License 2.0

---

**最后更新**: 2026-03-26
