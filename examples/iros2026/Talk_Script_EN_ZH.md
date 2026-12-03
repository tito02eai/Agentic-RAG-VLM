# IROS 2026 v8：讲稿与播放提示

对应本包 Agentic_RAG_VLM_Talk.pptx。共六页，约 328 个英文词，排练目标 2 分 52 秒，尚未真人实测。视频 38.2 秒，与 P5 讲解同时播放。

| 页 | 时段 | 内容 |
|---|---|---|
| 1 | 0:00–0:18 | Agentic RAG-VLM |
| 2 | 0:18–0:42 | HAA-RAG: affordance-aware experience retrieval |
| 3 | 0:42–1:15 | Agentic RAG-VLM framework |
| 4 | 1:15–1:47 | Component comparisons reported in the paper |
| 5 | 1:47–2:32 | Recipe-guided ingredient preparation in VLABench |
| 6 | 2:32–2:52 | Knowledge and feedback for task-level planning |

## P1：Agentic RAG-VLM

### English

Hello, I’m Tao Chen from Fudan University. Grasp planning needs experience that fits the object and feedback when actions fail. We present Agentic RAG-VLM, combining affordance-aware retrieval, scene constraints, and self-reflective planning.

### 中文释义

大家好，我是复旦大学的陈涛。抓取规划需要适合当前物体的经验，也需要在动作失败后利用反馈。我们提出 Agentic RAG-VLM，结合可供性感知检索、场景约束与自反思规划。

### 讲解提示

看镜头开场，不朗读全部作者和长标题。


## P2：HAA-RAG: affordance-aware experience retrieval

### English

Similar-looking objects may require different grasps. HAA-RAG first matches object categories, then checks compatibility using affordance type, material, fragility, and graspable region. It combines this compatibility with visual similarity to rank candidates and retrieve the top three experiences. The figure illustrates how these stages select relevant grasp strategies.

### 中文释义

外观相近的物体可能需要不同的抓法。HAA-RAG 首先匹配物体类别，再通过可供性类型、材质、脆弱性和可抓区域检查兼容性，最后结合视觉相似度重排候选，检索前三条经验。图中展示这三个阶段如何筛选相关抓取策略。

### 讲解提示

对应论文原图 fig.2.png。沿右图三个彩色筛选层级从上向下讲解，左侧文字用于概括。原图包含细节数字，不逐个朗读。


## P3：Agentic RAG-VLM framework

### English

The full framework connects perception, planning, and execution. Retrieved experience guides grasp selection. Scene-graph reasoning adds constraints for collisions, container contents, support, and occlusion. Robot skills execute the plan, while the agent monitors outcomes. When an action fails, self-reflection selects parameter tuning, a different grasp method, or replanning within a retry budget. Successful grasps enter episodic memory for reuse in later tasks.

### 中文释义

完整框架连接感知、规划与执行。检索经验指导抓法选择，场景图推理补充碰撞、容器内容物、支撑和遮挡约束。机器人技能执行计划，智能体监测结果。动作失败后，自反思模块在重试预算内选择调整参数、更换抓法或重新规划。成功抓取进入情景记忆，供后续任务复用。

### 讲解提示

对应论文原图 fig.1.png。先指左侧输入，再指中央检索与场景图模块，随后指右侧执行、失败诊断与三级重试，最后指下方记忆库。不逐项朗读全部小标签。原图中的 Qwen3-VL 是论文框架标注，P5 后续演示使用 Qwen3.5-4B 保存的规划收据，二者不混称同一次实验。此页介绍方法设计，不表示 P5 覆盖所有恢复层级。


## P4：Component comparisons reported in the paper

### English

The paper evaluates twelve tasks using an analytical grasp-quality model. Overall success is seventy-eight point three percent for the full system, twenty-five without HAA-RAG, and forty-six point seven without recovery. On interactive tasks, removing the scene graph reduces the reported rate from sixty-four point two to twenty-five percent. These are comparisons within this evaluation setting. The heuristic baseline remains stronger on single-grasp and long-horizon tasks.

### 中文释义

论文用解析抓取质量模型评估十二项任务。总体成功率分别为：完整系统 78.3%，无 HAA-RAG 25.0%，无恢复机制 46.7%。交互任务中，去掉场景图后，报告成功率从 64.2% 降至 25.0%。这些是该评估设置下的比较；启发式在单抓和长程任务上仍更高。

### 讲解提示

先指左图 Full，再依次指右侧三个模块比较。Overall 与 Interactive 的分母不同，不能混称总体结果。保留质量模型及原始日志状态页脚，不声称新实验复现了旧表。


## P5：Recipe-guided ingredient preparation in VLABench

### English

This VLABench simulation separates two uses of retrieval. Recipe knowledge determines what to pick: the model proposes broccoli, cheese, and fish, while the specified recipe contains only broccoli and cheese. HAA-RAG retrieves grasp cards for the selected ingredients, which connect to a top-approach robot skill. The execution reuses the stored model plan. Both ingredients are released onto the plate, followed by hand retraction and settling checks. This case demonstrates knowledge-guided planning and execution, rather than failure recovery.

### 中文释义

这个 VLABench 案例区分检索的两种作用。菜谱知识决定拿什么：模型提出西兰花、芝士和鱼，而指定菜谱只包含西兰花与芝士。HAA-RAG 为选定食材检索抓取卡片，并对接从上方接近的机器人技能。本次执行复用保存的模型规划。两个食材释放到盘中后，机械手回撤，并检查稳定状态。案例展示知识引导的规划与执行，不展示失败恢复。

### 讲解提示

切到 P5 立即点击视频，边播放边讲。先解释菜谱选择目标，再解释 HAA-RAG 检索抓取卡片，最后指向释放和回撤。视频是同一场景的完整新执行，使用保存的规划，不表示现场实时调用模型。菜谱为预设知识，本例不展示失败恢复。


## P6：Knowledge and feedback for task-level planning

### English

Agentic RAG-VLM uses retrieved experience and scene constraints to guide task-level planning. Robot skills handle motion, while feedback supports plan revision. The recipe case illustrates this integration. Broader physical evaluation and real-robot transfer are our next steps. Thank you, and I welcome your questions.

### 中文释义

Agentic RAG-VLM 利用检索经验与场景约束引导任务级规划。机器人技能负责运动执行，反馈支持计划调整。菜谱案例展示了这一系统集成。下一步是更广泛的物理验证与实机迁移。感谢聆听，欢迎提问。

### 讲解提示

看镜头收尾，不再重复数字或逐项解释框架。若整体超时可删去第三句，保留后续工作。

## 连续提词稿

Hello, I’m Tao Chen from Fudan University. Grasp planning needs experience that fits the object and feedback when actions fail. We present Agentic RAG-VLM, combining affordance-aware retrieval, scene constraints, and self-reflective planning.

Similar-looking objects may require different grasps. HAA-RAG first matches object categories, then checks compatibility using affordance type, material, fragility, and graspable region. It combines this compatibility with visual similarity to rank candidates and retrieve the top three experiences. The figure illustrates how these stages select relevant grasp strategies.

The full framework connects perception, planning, and execution. Retrieved experience guides grasp selection. Scene-graph reasoning adds constraints for collisions, container contents, support, and occlusion. Robot skills execute the plan, while the agent monitors outcomes. When an action fails, self-reflection selects parameter tuning, a different grasp method, or replanning within a retry budget. Successful grasps enter episodic memory for reuse in later tasks.

The paper evaluates twelve tasks using an analytical grasp-quality model. Overall success is seventy-eight point three percent for the full system, twenty-five without HAA-RAG, and forty-six point seven without recovery. On interactive tasks, removing the scene graph reduces the reported rate from sixty-four point two to twenty-five percent. These are comparisons within this evaluation setting. The heuristic baseline remains stronger on single-grasp and long-horizon tasks.

This VLABench simulation separates two uses of retrieval. Recipe knowledge determines what to pick: the model proposes broccoli, cheese, and fish, while the specified recipe contains only broccoli and cheese. HAA-RAG retrieves grasp cards for the selected ingredients, which connect to a top-approach robot skill. The execution reuses the stored model plan. Both ingredients are released onto the plate, followed by hand retraction and settling checks. This case demonstrates knowledge-guided planning and execution, rather than failure recovery.

Agentic RAG-VLM uses retrieved experience and scene constraints to guide task-level planning. Robot skills handle motion, while feedback supports plan revision. The recipe case illustrates this integration. Broader physical evaluation and real-robot transfer are our next steps. Thank you, and I welcome your questions.

## P5 演示范围与核验

- 新录像来自同一冻结场景和原始规划收据的重跑，不是旧视频拼接、补帧或生成的结尾。
- 菜谱检索决定目标食材。HAA-RAG 返回食材抓取卡片，执行器绑定顶部接近的取放技能。它们不是同一个检索步骤。
- 本例不证明 HAA-RAG 优于其他抓法；没有运行该案例的抓法对照。force_n 和 aperture_m 在现有执行绑定中仅记录，不能声称物理控制器执行了检索力度或开度。
- 原执行在容器判据满足后提前结束。本次抑制提前终止，让技能完成释放，随后增加 15 cm 开手回撤和静置采样；保留原任务判据，未设置物体状态或修改奖励。
- 最终验证：两件食材在三个采样点均位于盘子容器范围内、不再被抓持，距离末端超过 8 cm，采样窗口内位置偏移小于 2 mm。原始数值和模拟时间见 completion_verification.json。仅是该次运行的有限窗口检查，不是长期稳定性或跨种子成功率。
- P4 是论文报告的解析模型评估，P5 是后续 VLABench 单例演示。两者不是同一组实验。
- P3 的 Qwen3-VL 是论文原图标注，P5 使用保存的 Qwen3.5-4B 规划收据。

## 录制前

1. 在实际 PowerPoint/WPS 放映模式试播 P5，确认视频完整播放。当前只检查嵌入结构，未验证你的录制设备。
2. 完整试讲一次，目标 2:52。若超时，先精简 P6，保留评估条件与案例范围。
3. 本包 Poster 已同步为当前完整取放案例。作者单位及 Poster 位置标识仍需与最终会议信息核对。
4. 原图以原始像素嵌入。仅使用可编辑文字修正 P3 底部 Eelf-Reflective 拼写，其余图内内容未修改。

## 来源

- 论文：LOCAL_PATH/ct/CARVE-VLA/paper/Agentic-RAG-VLM/main_final.tex
- 原图：LOCAL_PATH/ct/CARVE-VLA/paper/Agentic-RAG-VLM/figures/fig.1.png 和 fig.2.png
- 规划：LOCAL_PATH/ct/CARVE-VLA/artifacts/vlabench/agentic_cook_dishes_20260901/seed_007/planner_receipt_v2.json
- 执行：LOCAL_PATH/ct/CARVE-VLA/artifacts/vlabench/presentation_cook_completion_20260915/seed007_v2/result.json
- 释放核验：LOCAL_PATH/ct/CARVE-VLA/artifacts/vlabench/presentation_cook_completion_20260915/seed007_v2/completion_verification.json
- 新录像：LOCAL_PATH/ct/CARVE-VLA/artifacts/vlabench/presentation_cook_completion_20260915/seed007_v2/episode_success_True.mp4

## 本次核验修复记录

第一轮新执行已完成释放与回撤，物理状态检查通过，但旧记忆检查在芝士下落时立即采样，导致 agentic_success=false。随后增加释放与静置检查通过后的 Verify/PostSettleMemoryUpdate 条件分支，保留早期事件。第二轮即时入盘判据已经通过，因此未触发该补充更新分支，不能把此录像称为记忆纠错或失败恢复演示。本版使用第二轮完整录像；第一轮原始结果保持不变。
