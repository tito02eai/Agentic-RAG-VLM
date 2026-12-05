# 图像、深度与相机资料核对

核对日期为 2026 年 12 月 5 日至 6 日。此次查找覆盖 D 盘原仓库及忽略文件、LAMA ZIP 与历史 Git 对象、编辑器历史，以及远端 Agentic-Policy 保存的研究材料。

## 已确认的一月图像经验

[逐条索引](january_visual_experience_index.json)关联 12 张历史 JPG、12 条经验 ID 与存档视觉特征。每条列有图片 SHA-256、640×480 尺寸、记录内时间和数据库导出定位。

原 Chroma 的 `grasp_experiences` 集合包含这些记录。存档视觉向量为 768 维非零单位向量，Chroma 的文本检索向量维数为 1024。经验字段包含物体名、类别、抓取参数和成功标签。

图片由历史 [build_knowledge_base.py](../../../historical_source/4f88288/robot_grasp_rag/scripts/build_knowledge_base.py) 使用 PIL 绘制，再送入视觉编码器。可以沿图片、经验 ID、特征与生成源码核对其来源。

同一数据库的 `grasp_experiences_expanded` 包含另一批 120 条经验，其视觉字段全部为零向量，原生成器在关闭图像生成时写入这个值。论文主表的 116 条解析经验采用另一套整数 ID 和生成逻辑，当前资料尚未建立其与这 12 张图的逐条对应。

## 恢复的相机源码

[相机配置索引](historical_camera_sources.json)保留两套旧源码中的参数和文件指纹。

- `record_demo_video.py` 保存演示相机的距离、偏航、俯仰、目标、FOV 和裁剪面。该程序保存 RGB，取图时丢弃深度返回值。
- [pybullet_env.py](../../../historical_source/4f88288/robot_grasp_rag/simulation/pybullet_env.py)与历史 Git blob `1134bac334242de070d25c8875246bea71fae27f` 逐字节一致，包含 RGB 与 OpenGL 深度缓冲的获取实现。该文件的默认视线与 up 向量共线，使用时需要有效的相机配置。深度缓冲需要转换后才得到米制深度。

本次对旧 ZIP、原仓库、历史对象和编辑器媒体附件的检查，尚未找到与原主批次逐轮绑定的已保存数值深度及相机内外参文件。后续独立资料的来源和匹配范围见本页后续索引。

## 已恢复的后期检索资料

[来源与逐文件指纹](later_source_manifest.json)记录从工作站复制的 102 个现存文件，共 7,865,736 字节。原文件按相对目录保存在 [later_source](later_source/)，保留两组数据及其互相引用的关系。

| 输入 | 现存文件 | 已核查的内容 |
| --- | --- | --- |
| 96 条经验及 12 查询 | [经验库](later_source/paper/published_experiments/rebuild_retrieval/evidence/panda_proxy_full/experience.json)、[图片索引](later_source/paper/published_experiments/rebuild_retrieval/evidence/panda_proxy_full/samples.json) | 24 张建库图、12 张查询图、144 次既有试提记录、标签锁与 CLIP 特征。 |
| 116 条经验及 12 新查询 | [经验库](later_source/paper/published_experiments/rebuild_system/evidence/retrieval_116/experience116.json)、[新增图片索引](later_source/paper/published_experiments/rebuild_system/evidence/retrieval_116/samples.json) | 在上批 96 条上增加 20 条经验，使用 29 张参考图和 12 张新查询图；116 条的标签为 43 正、73 负。 |
| 图像生成与评价源码 | [采集](later_source/paper/published_experiments/rebuild_retrieval/collect.py)、[检索](later_source/paper/published_experiments/rebuild_retrieval/rank.py)、[116 条扩展](later_source/paper/published_experiments/rebuild_system/retrieval116.py) | 图像来源、物理试提判据、经验条目生成、真实视觉特征与排序。 |

这两组资料是后期独立重建。物体使用参数化几何代理，每张参考图关联多种抓取策略，所以经验条数与图片数不同。检索测试的对象属性由协议提供。标签来自该批物理试提的接触与保持判据，具体范围见其[原始说明](later_source/paper/published_experiments/rebuild_retrieval/README.md)。

图片索引保存 view matrix、projection matrix 与裁剪框。矩阵对应裁剪前的方形渲染画面，换算裁剪图内参时需要调整主点。采集代码保存 RGB 裁剪图，取图时丢弃深度返回值；因此这批资料可用于 CLIP 检索核对，Qwen 数值深度输入还需有对应的深度帧。

来源清单中的 Git HEAD 记录工作环境版本。这些数据来自当时的工作树，文件身份以各自 SHA-256 为依据。

## 已恢复的 RGB-D 工程样本

[RGB-D 与标定索引](rgbd_sample_index.json)关联一组已有 YAM 工程观测。原件及相关源码按路径保存在 `later_source/local/output/`，逐文件来源见 [YAM 清单](yam_source_manifest.json)。

- RGB 尺寸为 640×480，数值深度为同尺寸 float32 数组，单位为米。
- 相机内参焦距为 579.411 像素，主点为 (319.5, 239.5)，外参和畸变定义保存在已有 `calibration.json`。
- 这份独立保存的标定配置与该回合源码里的静态 top 相机一致。按原前景像素规则反投影，四个候选的三维中位位置均与当时结果记录一致。
- 数据来自 11 月的 YAM MuJoCo 工程，记录中的任务为 `stacked_sort`。它可用于检查数值深度读取、坐标系和投影接口。原 Franka 论文逐轮输入的身份仍以其历史记录为准。

## 已恢复的整系统代表记录

[选取清单](paired_source_manifest.json)保存后期整系统记录的来源。其 [paired_v1](later_source/paper/published_experiments/rebuild_system/evidence/paired_v1/) 目录包含原有 JSON/log、20 张场景 RGB 与对应的 20 张 crop，覆盖 12 个主任务的首试各阶段、3 个 OOD 首试和一个恢复实例。完整的其他帧仍在原工作站。

[代表输入关联索引](paired_selected_input_index.json)逐项关联这 20 组图片、裁剪框、模型条件和原始观测记录。图像指纹和四种条件的保存提案已核对一致。

本批 JSON 保留 450 个新初态、实际 Qwen 提案、动作、解析几何与回合记录。对应 [README](later_source/paper/published_experiments/rebuild_system/README.md)说明模型在四种已定义技能中选择，物体属性与候选裁剪由任务提供。它支持核对后期多模态推理及执行组织的实现，使用的是该批明确的技能和评价协议。

## 与原论文的对应

| 原论文环节 | 本次找回的可核查材料 |
| --- | --- |
| 图像经验与编码 | 一月的 12 条图像经验可追溯图片、存档视觉向量与生成代码。 |
| HAA-RAG 检索 | 后期 116 条经验、29 张参考图、12 张独立查询图，以及原有真实 CLIP 向量和排序记录已完整保存。 |
| RGB-D 与坐标转换 | YAM 样本的数值深度、相机配置和四个候选世界坐标可以交叉复核。 |
| 多模态模型参与规划 | 后期整系统的 Qwen 输入、提案、动作与代表场景图可以按其协议阅读。 |

原主表的 116 条解析经验与后期 116 条物理试提经验具有各自的 ID、标签和评价过程。新增资料完善了方法实现与独立验证材料，原主表的逐轮关联仍由历史审核包核对。

## 离线核查

在仓库根目录执行以下命令，需要 Python 3.10 或以上、NumPy 和 Pillow。

~~~bash
python -B reproducibility/iros2026/recovered_inputs_20261205/verify_existing_inputs.py
~~~

程序检查恢复文件的 SHA-256、12 条早期图像经验关联、相机源码指纹，再调用保存资料自带的核验入口，重算 96 条与 116 条经验的既有排名和标签。核验过程读取已有图片、向量与记录。
