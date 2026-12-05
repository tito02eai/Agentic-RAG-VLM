# 原论文对应实现补充（2026-12-06）

本次在保留原文件的基础上，按原论文完善可独立审查的代码与接口。**没有重新运行论文实验、调用模型、训练、生成场景或改写论文表格。** 本页中的“已补”表示补充代码及其软件检查已经具备，不能解释为这些代码在历史投稿批次中运行过。

## 先看哪些文件

- [原论文与历史代码逐项对照](../thesis-review-20261204/evidence/review/论文与源码对照.md)：原件支持到哪一步。
- [论文任务与参数协议](paper_protocol.json)：Table I 物体、12 任务、7 组配置、已知历史差异。
- [本次补充代码](paper_completion/)与[统一入口](run_paper_completion.py)：以后使用真实输入验证时的实现。
- [此前完善的模型接口](MODEL_RECONSTRUCTION.md)：真实 CLIP 编码、Qwen RGB-D 动作落地。
- [找回的图像与 RGB-D 索引](recovered_inputs_20261205/README.md)：各批资料来源和可关联范围。

## 本次补齐范围

| 论文对应项 | 补充实现 | 当前可确认的范围 |
| --- | --- | --- |
| Table I / Sec. V-A 物体与任务 | `tasks.py`、`paper_protocol.json` | 转录 12 种物体及 6 SG / 4 IT / 2 LH 的任务要求；明确手机旁酒杯、侧抓螺丝刀、杯/苹果/方块清桌、按脆弱度排序。物体身份、位置、实际属性和目的地由观测及调用方提供，不用论文参考属性覆盖观测。 |
| 真实 VLM 在 Full 闭环中参与 | `planning.py` → `TaskAwareReasoner` → 现有 `VLMReasoner` | 实际客户端负责执行前审查与失败反思，记录任务、候选策略、约束、简短决策、原始回复和图像哈希。数值抓取建议仍来自检索/约束工具，遵循论文算法 1 的 InitGrasp → Thought → Action → Observation 顺序。 |
| Qwen3-VL-8B 单独基线 | `QwenOnlyPipeline`、已有 `action_from_reply()` | 用模型返回的像素、方向、开距、力度与抓取类型，通过数值深度和相机内外参落到世界坐标；没有固定参数或真值位置兜底。缺图像/深度/标定、模型身份不符或返回无效时保留错误。 |
| HAA-RAG 与单模块消融 | `make_pipeline()`、现有 `HAARetriever` | Full 和消融要求带来源的 768 维 CLIP ViT-L/14 知识库、匹配编码空间的查询特征。四种消融分别只关闭恢复、记忆、场景图或检索；不把旧版同时关闭多个组件的分支作为新消融。 |
| LH 的目标顺序与完成条件 | `build_paper_task()`、`runner.py` | 支持由公开观测组织多目标操作，每完成一个子目标后重新观测；支持有场景图时的支撑依赖调度。排序对象、升/降序和目的地必须声明。LH 必须有目标/目的地一致的放置回执，单次抓住不算整项完成。 |
| Panda FK/IK 与关节限位 | `kinematics.py` | 读取归档 Panda 七关节 MJCF，实施纯数学 FK、有界数值 IK，以及位置/姿态残差和限位复核；不再用桌面半径检查冒充 IK。 |
| Table III 的耗时记录 | `timing.py`、`TimedClient` | 用单调时钟记录独占阶段、总耗时、未归属时间和预热标记。计时覆盖实际请求完成；异步执行器须先同步再返回。没有为旧表六个秒数生成替代记录。 |
| Table V 的约束满足评价 | `metrics.py` | 对避碰、内容保持、支撑依赖、遮挡处理读取执行后测量；分别记录满足/违反/缺测/无活跃约束。成功重试不能抹掉之前的违反。统一入口在所有配置下使用同一外部约束评价，不让消融关闭评价器。 |
| 来源及回执关联 | `input_validation.py`、`runner.py` | 校验配置、知识库 SHA-256、输入来源、机器人 base/TCP，保存观测、模型调用、动作、IK 与执行回执；每次执行绑定 attempt_id、执行前观测和新的执行后观测。输出以新文件保存。 |

### 三类材料分别保留

1. **历史原件**：`historical_source/`、`paper/`、`results/`、`reproducibility/thesis-review-20261204/`。原有试次、表格、论文和清单保持原样。
2. **找回的已有输入**：`recovered_inputs_20261205/`。其中早期 12 条图像经验、后期 Panda 116 条知识库及查询图、YAM RGB-D 和相机资料都有自己的批次与来源，不能直接当作旧表全部试次的输入。
3. **后补实现**：本目录的 `paper_completion/`。补充实现日期、实现约定和未来新记录独立标注。

## 运行入口和执行器契约

统一入口默认要求显式选择检查或执行。`--check-config` 只读配置、文件及其哈希，**不会导入环境执行器，也不会调用模型**。

```bash
python reproducibility/iros2026/run_paper_completion.py --help
python reproducibility/iros2026/run_paper_completion.py --config /path/to/run.json --check-config
```

`--run` 是以后明确启动新试次的入口，本次没有执行。配置中的相对 `output` 和 `experience_store` 路径相对配置文件所在目录，其他执行器输入由 `adapter_config` 声明。配置需要：

| 配置字段 | 要求 |
| --- | --- |
| `schema_version` / `task_id` / `profile` / `seed` | 版本 1、协议中的任务与配置、明确 uint32 种子。种子同时交给执行器才能约束其随机性；本入口没有推断旧进程的 `PYTHONHASHSEED`。 |
| `observation_origin` | `archived`、`new_render`、`new_capture` 或 `software_test`。软件测试输入必须标为 `software_test`。 |
| `adapter` / `adapter_config` | `模块:工厂` 和有限 JSON 参数；工厂接收该字典及入口注入的同一 `seed`，并返回执行器。禁止在公开配置中写明文口令或令牌。 |
| `output` | 未存在的新文件；不能位于上述历史原件或找回输入目录中。 |
| `model` / `endpoint` | 模型组要求 Qwen3-VL-8B 和 HTTP(S) 地址；响应也须标明该模型。启发式组无需模型。模型 revision/量化设置仍须随实际服务另存。 |
| `experience_store` / `experience_store_origin` / `experience_store_sha256` | Full 及四个单模块消融要求知识库文件、来源与正确哈希。`w/o HAA-RAG` 装载相同库以固定配置指纹，但禁用检索结果。VLM-only / Heuristic 不接收知识库。 |
| `robot` | 显式 `world_from_base`、`attachment_to_tcp` 两个 4×4 刚体变换，以及非空 `tcp_source` 来源说明。数值须来自对应模型或标定，不提供虚构的“已标定”默认值。 |
| `warmup` | 布尔值，默认 false。仅用于以后真实计时的预热标识。 |

执行器提供以下接口：

```python
bindings: dict           # 论文角色 -> 已观测对象 ID
destinations: dict       # 对象 ID -> 已核对的执行目标标签
observe() -> ObservationPacket
grasp_pose(action, packet) -> dict
execute(action, destination, joints_rad, *, attempt_id, pre_observation_id) -> dict
```

- `ObservationPacket` 包含 `PlanningObservation`、来源类型和来源说明。`objects` 是公开感知结果，不能把评价器真值伪装成模型感知；若使用人工标注，应明确写入来源。模型组须提供当前图像；RAG 组须提供实际 CLIP 特征。现有入口不会自动把输入属性声称为 VLM 识别结果。
- VLM-only 另需配准数值深度、K、camera_to_world，随 `grounding_provenance` 保存原文件关联。深度可视化不能代替米制深度。第一张模型输入为原始 RGB。
- `grasp_pose()` 返回 `tcp_rotation_world`、`approach_direction_world`、`source`，明确用 TCP +Z 表示接近运动方向。完整姿态还需要夹爪闭合轴/roll 的选择规则，须由适配器按观测几何声明。论文只给接近方向，这个补全规则属于后补实现约定。
- 侧抓任务需要显式水平接近方向；Full 及消融读取 `scene_context.grasp_approach_directions[target]` 和其来源，不猜测侧向角度。Heuristic 保留其顶抓规则，不能为通过任务而偷偷切换成侧抓。
- `execute()` 返回 `success`、`source`、`attempt_id`、`pre_observation_id`、唯一的 `post_observation_id`、`observation_id=post_observation_id` 和七因子 `quality_factors`。回执缺失与实际失败分别记录。受保护对象需要 `protected_objects_unchanged`；LH 另需 `placement_verified`、`completed_target`、`completed_destination`。
- 四类约束通过 `constraint_checks` 中带来源的布尔检查，或 `source + measurements` 中的实际测量评价；具体字段见 `metrics.py`。规划阶段推断出约束不等于已经满足。
- 支持依赖调度属于场景图功能；`w/o Scene Graph` 不接收该调度帮助。外部任务与约束评价对各配置保持一致。
- 可选 `path_validator` 供遮挡路径验证。**FK/IK 只验证目标姿态，不验证整臂、夹爪或完整轨迹无碰撞。** 当前统一入口还需要执行器实现夹爪包围盒、路径与接触等检查；没有把接口存在写成已完成碰撞实验。

每轮开始清空情景记忆，记忆只在本轮多步骤任务中保留。失败后的 L1/L2 沿用已绑定观测及修正策略；需要位置重试或 L3 重规划时强制重新观测。每个子目标结束后重新观测。该会话边界属于本次明确的实现选择，不能据此解释旧表记忆组差值。

统一入口的计时起点位于环境和知识库装载之后，覆盖策略构建与本轮调用。公开观测提供器内部的感知/CLIP 计算计入 `observe`；检索、场景约束和记忆查找合并计入 `planning`，当前没有单独拆出三者的耗时。未归属时间单列，错误试次也保留在相应统计分母中。不能把该口径直接套用于旧表 III 的秒数。

Panda 默认模型末端是无手模型的 `attachment_site`，不是夹爪中心；XML 已包含的 0.107 m 固定偏移不能再重复添加。数值 IK 在单个初值下未找到合格解，会保留为未完成检查，不能证明数学上不可达，也未在本入口中接入不可达位姿的恢复重试。

## 仍不能通过补代码补成历史事实的部分

| 尚缺关联 | 为什么本次不能补成原始证据 | 当前处理 |
| --- | --- | --- |
| 表 II 同批 Qwen 请求/响应与完整初态 | 固定参数分支和后来的真实模型调用属于不同路径/批次 | 原结果原样保留，新增真实调用入口；没有补写旧请求日志。 |
| 表 IV 种子 42 的 116 条经验原图、12 查询图和实际 CLIP 特征 | 已找回的后期 116 条库具有不同标签构成与数据来源 | 保留图像索引，允许未来用真实资料重新验证；不以同样数量冒充同一数据集。 |
| 12 任务完整历史 RGB-D、标定及派生随机种子 | 当前已有样本和相机资料只能关联其具体工程/试次 | 任务协议与运行记录接口已具备；完整场景和对应执行器仍须真实输入。 |
| 表 III 六个时间、表 V 75% 的执行后证据 | 对应逐轮计时/逐约束测量未找到；旧代码有常量或不同统计定义 | 补真实计时与测量代码，不重新解释旧数值。 |
| 五次重复、OOD 和硬件/量化结果的全部逐轮链路 | 部分只保留汇总，外部方法含估算，量化样例未绑定抓取试次 | 保留现有原件及原审核说明；本次不生成新汇总替代。 |
| 原机器完整环境锁定 | 现有依赖说明不等于当时安装环境快照 | 当前补充代码有依赖与软件测试，但不声称恢复了旧机器环境。 |

这些补充让“算法如何实现、任务如何组织、后续如何记录”更完整。它们不能单独证明旧结果曾由新链路产生。提交审查时，应将历史源码/结果与本页所列后补实现一起说明。

## 本次只做的软件核验

```bash
python -B -m pytest -q tests/test_paper_completion_tasks.py tests/test_paper_completion_planning.py tests/test_paper_completion_kinematics.py tests/test_paper_completion_metrics.py tests/test_paper_completion_inputs.py tests/test_paper_completion_runner.py
python -B reproducibility/thesis-review-20261204/evidence/verify.py
python -B reproducibility/iros2026/recovered_inputs_20261205/verify_existing_inputs.py
```

测试使用小型软件 fixture、注入客户端和执行器替身，检查任务绑定、单模块开关、无效回复拒绝、缺测处理、回执绑定、计时一致性及数学 FK/IK。它们不是抓取成功率实验。已有输入核验只读取归档文件和向量，不调用模型、不运行物理环境。新代码依赖 NumPy、SciPy、Pillow；测试另需 pytest。实际运行还需真实模型服务、输入资料与对应环境执行器。
