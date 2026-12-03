# LAMA-VLM 补充实验归档

本目录保存与 Agentic RAG-VLM 相关的工作区恢复材料。论文主表优先参考 [历史 Git 快照 4f88288](../4f88288/) 和 [论文结果核验](../../reproducibility/iros2026/)。

## 目录

| 路径 | 内容与来源 |
| --- | --- |
| [worktree/robot_grasp_rag/](worktree/robot_grasp_rag/) | 旧版抓取 Agent、VLM 适配、RAG、场景实验、开发依赖、Franka XML、实验图表及小规模经验样本。 |
| [worktree/results/iros2026/](worktree/results/iros2026/) | 工作区快照的备选解析结果、Franka/MuJoCo 仿真记录、图表和视频。同名文件可能来自不同实验批次。工作区快照的结果保留在此目录。 |
| [worktree/results/isaac_sim/](worktree/results/isaac_sim/) | 额外的 Isaac Sim 厨房及交互场景结果与日志，其中包括 VLM 服务和变体调用痕迹。场景、版本和输出口径按文件记录。 |
| [worktree/results/videos/](worktree/results/videos/) · [worktree/scripts/](worktree/scripts/) | 后续 LIBERO 与 π0 实验的视频和脚本。按原文件名归档。视频文件的重复关系见来源清单。 |
| [worktree/quantization/](worktree/quantization/) · [worktree/README_optimization/](worktree/README_optimization/) | 量化、推理、容器脚本与历史探索记录。 |
| [editor_history/](editor_history/) · [git_supplement/](git_supplement/) | 编辑器保留的代码与配置版本、从可读 Git 对象补出的表格和脚本。 |
| [data_exports/](data_exports/) | 从只读 SQLite 导出的可移植 Chroma 条目。原始 SQLite 数据库和索引保留在 `worktree/robot_grasp_rag/` 对应路径。 |

## 经验库与结果口径

- Chroma `grasp_experiences` 和 `grasp_experiences_expanded` 分别含 12 和 120 条条目，JSON 导出保留现存文档、元数据与向量。`grasp_affordance_memory` 含 10 条当前可读记录，JSON 向量来自 SQLite 中仍可读的写入队列，未保存在队列中的向量字段为 `null`，对应原始索引也已归档。
- 论文分析的 [116 条解析经验](../../reproducibility/iros2026/experience_bank_seed42.json)来自历史源码按种子 42 重建。补充工作区的检索 JSON 使用 108 条，另有仿真与开发结果。各文档保留自己的数据路径和计数。
- Isaac Sim 和 LIBERO 日志可以追溯各自的仿真批次。当前证据还无法将其中的模型调用与论文表 II 的每条解析仿真记录关联。部分报告带原归档的外部对照或探索性统计，比较设置以原始记录为准。

- LIBERO 的 38 个视频文件按 SHA-256 分成 23 份不同的录像。归档里有不同方法命名指向完全相同的视频字节，清单记录了这些文件组，核验时按同一份录像计。
- `realistic_benchmark_sota.json` 为原备份中保存的截断文件，以原始字节存档。编辑器历史中有未编辑完成的源码快照，作为开发记录保留。

## 核验与使用

[来源清单](manifest.json)逐项记录来源路径、原件 SHA-256、公开文件哈希和脱敏标记。已公开且字节一致的部分结果在清单中引用现有仓库路径。[SHA-256 清单](SHA256SUMS)用于校验公开的恢复文件。

历史依赖和运行设置见 [旧版 requirements.txt](worktree/robot_grasp_rag/requirements.txt)、[配置](worktree/robot_grasp_rag/config/config.yaml)与 [开发记录](worktree/README_optimization/EXPERIMENT_LOG.md)。工作区有跨目录依赖，查阅时优先参考各条目出处。恢复工作只校验源文件、数据和已有结果，没有重跑这些旧实验。模型权重、私有通信、安装环境、第三方整库和编辑器缓存留在本地。公开文本中的本机路径或凭据占位使用 `LOCAL_PATH` 或 `REDACTED_CREDENTIAL` 标明。
