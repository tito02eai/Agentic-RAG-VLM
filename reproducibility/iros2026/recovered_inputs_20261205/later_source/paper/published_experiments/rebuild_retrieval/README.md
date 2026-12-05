# Table IV 检索对照的独立重建

这是按原稿 **第 III-A 节的检索规则与 Table IV 的对照思路** 新做的一组实验。它不恢复原 116 条经验、12 个查询的逐条记录，不填回历史结果。对原文的转录仍在 [原结果文件](../results.json)；原稿 78.3% 的系统解析消融不在本轮重建范围内。

## 结果

实际完成 **144 次 PyBullet 仿真尝试**：96 次建库尝试（39 条保持通过，57 条未通过），48 次查询标注尝试。12 个查询全部保留；其中塑料瓶、玻璃花瓶、酒杯在当前四种抓法下没有合格策略。这个结果只表明当前技能和控制器的覆盖不足，不能判断这些物体本身无法抓取。

| 方法 | 首选命中 P@1 | 前三命中 Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| HAA-RAG | 9/12（75.0%） | 9/12（75.0%） | 0.750 |
| CLIP-Only | 6/12（50.0%） | 9/12（75.0%） | 0.611 |
| CLIP + 相同失败经验降权 | 8/12（66.7%） | 9/12（75.0%） | 0.708 |

HAA 和纯 CLIP 都命中 6 个，只有 HAA 命中 3 个，只有 CLIP 命中 0 个，均未命中 3 个。三个分叉是香蕉、螺丝刀、手机；前两个在给 CLIP 同样的失败降权后即消失。手机案例中，纯 CLIP 和加失败降权的 CLIP 首选都来自螺丝刀，HAA 首选手机经验的中心抓法，该抓法独立通过了查询侧试提。剩余 1 个差异不能单独归因于某个可供性维度，因为类别加权也不同。

因此，本批只支持“相对纯视觉排序，HAA 在固定技能池内把部分可试提策略提前到首位”。三种方法在前三命中相同，样本很小，且 3 个无法覆盖的查询均计入分母。不能写成对原论文数字的复现、显著优于加先验的基线、整任务成功率提升、物理抓放完成率或真机效果。

## 可审查的协议

1. [协议](protocol.json)以原表 12 种物体为蓝本，使用 12 种参数化几何代理；形状、颜色、质量、摩擦和夹持参数明确登记。手机和细长工具按桌面平放重排表中长宽高，苹果等用简单几何近似。它们不是原扫描资产，也没有易碎破坏、液体或全场景任务模型。
2. 每种物体用两个变体建库、另一姿态作查询。各在同一 Panda／平行夹爪上执行四种预定抓法：中心两种夹爪朝向、偏心两种。配置直接给定目标实例、类别、可供性和技能坐标系，图像裁剪用渲染分割；**两种检索都用同一候选图和类别，测试的是已识别对象上的策略检索，不测试 VLM 识别。** 新对象几何与库中是同族不同配置，不称新真实物体泛化。
3. 经验卡的成败来自建库试提。在查询上，**先**逐一执行四种技能，用 PyBullet 实际接触与物体高度判标签，写入哈希锁，**再**跑 CLIP 和排序。保持窗共 96 步；要求物体相对初始高度至少升高 9 cm、双指接触连续至少 72 步且结束仍保持。无可行技能的查询留在全队列分母。没有物体绑定、运行中瞬移、放置、动态恢复或重试。
4. HAA 使用原权重、阈值、类别候选和失败经验降权，与仓库原实现核验前三名。CLIP-Only 使用同一候选集，只比实际 CLIP ViT-L/14 余弦相似度。另报 CLIP+outcome，给基线加同样的失败降权，用来检查差异是否只是源经验成败先验。相同图像关联了四种动作，平局按预定哈希顺序处理，结果可能受平局影响。
5. 主报告给 12 个查询的 P@1、Hit@3 和 MRR；Hit@3 指前三至少出现一条可迁移策略，不假定与原文 P@3 的精确口径相同。原稿未给 Affordance Match 完整判分协议，这里不拿排序器自身的可供性分充当真值。另报有可行技能的子集与成对分叉。

## 文件和复算

- [冻结协议](evidence/panda_proxy_full/frozen_protocol.json)、[查询与图片索引](evidence/panda_proxy_full/samples.json)、[逐技能物理回执](evidence/panda_proxy_full/trials.json)、[排序前的标签锁](evidence/panda_proxy_full/label_lock.json)。
- [新结果与逐查询排序](evidence/panda_proxy_full/results.json)、[经验库](evidence/panda_proxy_full/experience.json)、[CLIP 特征](evidence/panda_proxy_full/clip_features.json)。源回执中包含每条试提保持窗的逐步高度、双指接触和运动阶段信息。
- 初次 `panda_proxy_v1` 启动在第一张图前因 PyBullet 20 部件复合杯具发生进程崩溃，无有效证据、不计入分母。复合资产改成 12 段杯壁、总部件数不超过 16，再冻结和运行完整队列；未依据任何抓取或排名结果修改。

从本仓库根目录复查已生成的证据，只需 Python 3.11、NumPy 和仓库代码，不加载模型或仿真。对数值分数允许 (10^{-12}) 的浮点舍入差，不放宽排序、标签、计数和证据哈希：

```bash
python -B paper/published_experiments/rebuild_retrieval/verify_portable.py \
  paper/published_experiments/rebuild_retrieval/evidence/panda_proxy_full
```

全新重跑需要新输出目录。采集使用 Python 3.11 / PyBullet 3.2.5 / NumPy 1.26.4 / Pillow 12.1.1；排序使用 Python 3.11 / PyTorch 2.7.0 / Transformers 4.57.6 / NumPy 1.26.0 / Pillow 11.3.0 和本地官方 CLIP ViT-L/14 权重。可分环境运行，均为 CPU。推理权重身份和哈希写入 `clip_features.json`，不需要提交权重。

```bash
python -B paper/published_experiments/rebuild_retrieval/collect.py <新输出目录>
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 python -B \
  paper/published_experiments/rebuild_retrieval/rank.py <新输出目录> --clip <本地CLIP路径>
```
