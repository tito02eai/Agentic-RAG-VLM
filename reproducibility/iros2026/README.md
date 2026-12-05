# IROS 2026 实验归档与核验

This directory accompanies the Agentic RAG-VLM paper. It provides read-only verification of the recovered analytical results and separate entry points for future model-backed reconstruction.

本文档对应 [Agentic RAG-VLM 论文](https://arxiv.org/html/2606.31200v1)。历史提交 `4f8828876cc325d312a652bc48b4554cc3d3820b` 的[源码与逐轮结果](../../historical_source/4f88288/)按照已恢复的版本保存。本目录整理如何核对这些材料，以及论文描述与已恢复实现之间的差异。

## 历史结果核验

| 材料 | 支持的结论 |
| --- | --- |
| [表 II 逐轮原件](../../historical_source/4f88288/results/iros2026/ablation_results.json)与[重算报告](table_ii_recount.json) | 从每组 360 条记录重算 7 组对照。各组分项和总体成功率与论文表 II 一致。完整系统成功 282/360。 |
| [五次重复统计](../../historical_source/4f88288/results/iros2026/statistical_results.json) | 归档中的完整系统五次运行均值为 78.7%，样本标准差为 1.8 个百分点。 |
| [表 IV 检索原件](../../historical_source/4f88288/results/iros2026/retrieval_results.json)与[核验报告](table_iv_retrieval_check.json) | 用历史生成器和种子 42 从 28 种物体模板导出 116 条解析经验。经验记录包含物体属性、可供性、抓取参数、模拟成功标签和合成向量。用归档查询生成逻辑重算后，所有字段均与历史检索 JSON 一致。 |

在仓库根目录执行下列命令。先核对历史源文件的 SHA-256，再将结果写入新的本地路径。表 IV 核验沿用历史生成器，核验环境为 NumPy 1.26.4。两条命令均无需模型服务或 GPU。可直接下载 [种子 42 的 116 条解析经验](experience_bank_seed42.json)。文件从已恢复的生成器导出，沿用合成向量。

~~~bash
python reproducibility/iros2026/verify_historical_table.py historical_source/4f88288/results/iros2026/ablation_results.json --output table_ii_readback.json
python reproducibility/iros2026/verify_historical_retrieval.py --output local/iros2026_retrieval_check
~~~

## 论文与已恢复版本的差异

- **表 II 的完整组（Full System，282/360）。** 在四月版解析评测中，[规划函数](../../historical_source/4f88288/run_full_experiments.py#L864)根据仿真对象属性检索经验，结合成功抓取的记忆和场景约束确定抓法、夹爪开距和力度，失败后[按规则调整并重试](../../historical_source/4f88288/run_full_experiments.py#L1100)；这条执行路径没有调用 Qwen，也没有读取预先生成的模型回答。
- **表 II 的模型基线。** 归档中名为 VLM-Only 的组成功 90/360。已恢复的[执行分支](../../historical_source/4f88288/run_full_experiments.py#L1417)使用固定抓取参数。论文 `V-A 描述 Qwen3-VL-8B，目前归档缺少能与该表逐轮关联的模型响应及原始观测。90/360 对应归档的固定参数基线。
- **表 IV 的视觉特征。** 历史检索脚本使用种子控制的 64 维合成视觉向量和 128 维合成文本向量。论文 `III-A 描述 CLIP ViT-L/14 视觉编码，目前缺少该批 116 条经验及 12 个查询的对应原始 RGB。
- **任务与初态。** [论文协议](paper_protocol.json)标注手机的邻近物体、侧向抓取任务和长程任务在论文与归档版本之间的差异。归档可逐组核对任务编号与试次。历史代码利用 Python `hash(task_id)` 派生试次种子，逐轮结果未单独保存派生种子或完整初态。

## 后续独立复现入口

**2026-12-06 更新：** [原论文对应实现补充](PAPER_COMPLETION.md)整理本次补齐的 12 任务、模型驱动 Full/基线、单模块消融、Panda FK/IK、执行后约束评价、真实阶段计时与统一入口。所有补充代码和既有原件分别保存；本次只做软件检查及已有记录核验，没有重跑实验。

[论文协议](paper_protocol.json)记录 Franka Panda 解析仿真设定、12 个任务、7 组对照、重试预算、检索超参数及评分权重。复现入口复用仓库现有模型接口，使用新文件记录输入和输出。

[模型接口完善说明](MODEL_RECONSTRUCTION.md)记录 2026 年 12 月 5 日补齐的动作评价链路、CLIP 排名记录、输入要求及离线检查命令。

[已找回的图像、RGB-D 与相机资料](recovered_inputs_20261205/README.md)提供历史图像经验的关联索引、后期检索与整系统原文件，以及配套 RGB-D 样本的离线检查。

| 脚本 | 输入 | 输出 |
| --- | --- | --- |
| [CLIP 检索](run_clip_retrieval.py) | 上述历史验证脚本导出的 `experience_bank_seed42.json`、对应 116 条记录的 RGB 清单、12 张独立查询图、完整 CLIP ViT-L/14 权重 | 新图像输入上的检索指标、逐级得分、排名与图像来源。可选择编码设备和批量。 |
| [Qwen3-VL-8B 调用](run_qwen_only.py) | 论文任务的配准 RGB-D 清单、兼容模型接口。评价模式另需数值深度、相机内外参和场景状态。 | 观测哈希、模型回复和动作建议。`--evaluate` 将单抓与交互任务的模型动作转换到世界坐标，并送入历史解析评分器。 |

两份入口均支持 `--help` 和 `--check-inputs`。CLIP 图像清单包含 `reference_images` 和 `queries`，参考图提供 `exp_id`、`rgb`、`sha256`、`superclass` 和 `origin`，查询另需 `id`、`category`、`affordance_type`、`material`、`fragility` 和 `region`。Qwen 清单是包含 `task_id`、`trial_id`、`origin`、`rgb`、`depth` 的 JSON 数组，`depth` 为同尺寸配准的深度可视化。两份清单中的文件路径相对清单目录，`origin` 可填 `archived`、`new_render` 或 `new_capture`。

本目录发布了历史结果核验和代码入口。新的真实 CLIP 与 Qwen 评估仍待准备输入和运行，后续结果应使用独立的实验记录和表格。

## 补充资料

[补充实验归档](../../historical_source/lama-vlm-recovery/)保存了另一工作区快照的源码、配置、Chroma 经验数据、仿真结果和日志。[IROS 展示材料](../../examples/iros2026/)提供海报、报告和后续单例演示。这两批资料各有独立出处与实验设置。

[公开 YAM 归档复核](archived_clip_check.json)使用已有的 768 维 CLIP 向量对库内样例进行来源核验和检索检查。`python reproducibility/iros2026/verify_clip.py --archived-vectors --output yam_archive_check.json` 可复查。YAM 样例与 Franka 论文实验使用不同的对象和流程。
