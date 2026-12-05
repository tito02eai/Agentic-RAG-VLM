# 按论文完善 Qwen 与 CLIP 实验接口

本页对应 2026 年 12 月 5 日补充的模型实验入口。方法与参数依据原论文第三节、第五节及[论文协议](paper_protocol.json)。源码审核材料的入口见[审核索引](../thesis-review-20261204/源码审核索引.md)。

## 已补齐的连接

| 项目 | 对应论文 | 本次实现 |
| --- | --- | --- |
| Qwen 直接规划 | Qwen3-VL-8B 接收 RGB-D 与指令，输出抓取动作 | 从真实模型回复中读取接触像素、接近方向、开距、施力和抓法，结合数值深度及相机标定转换为世界坐标。 |
| 抓取动作评价 | Franka 解析仿真与七因素评分 | 使用历史解析模拟器评价模型给出的动作，保留动作、结果、因素与耗时。单抓和交互任务使用一次尝试。 |
| 视觉特征 | CLIP ViT-L/14 | 使用所提供参考 RGB 和查询 RGB 计算真实图像特征。编码器身份及图像来源随结果记录。 |
| HAA-RAG | 类别、可供性、视觉三级检索 | 复用工程中的 HAA-RAG 方程，保存双方候选排名、分项得分和评价定义。 |

代码检查使用小型测试输入和模型回复测试替身。真实模型评价需要另行提供下面的图像和标定材料。

## Qwen 规划与解析评价

仓库原有 `run_qwen_only.py` 支持观测清单检查和动作建议记录。添加 `--evaluate` 后，模型动作会进入坐标转换和解析评价。

~~~bash
python reproducibility/iros2026/run_qwen_only.py --observations /data/qwen_cases.json --evaluate --check-inputs

python reproducibility/iros2026/run_qwen_only.py --observations /data/qwen_cases.json --evaluate --endpoint http://127.0.0.1:18070/v1/chat/completions --model Qwen/Qwen3-VL-8B-Instruct --max-cases 1 --output /data/qwen_eval_20261205.jsonl
~~~

每个试次应提供以下材料。

- 配准的 RGB、深度可视化和数值深度。可视化用于模型输入，数值深度用于计算三维位置。
- 相机内参矩阵 K、相机到世界坐标的变换 T，以及深度值转换为米的比例。
- 论文任务 ID、试次 ID、数据来源和显式随机种子。
- 用于解析评分的场景对象状态和目标 ID。

下面是单个试次的字段示例。图像路径、矩阵、深度比例和场景参数应填写实际值，示例中的数字只用于说明格式。对象 `size` 为半尺寸，`target_id` 按对象数组从 0 编号。

~~~json
[
  {
    "task_id": "SG_cup",
    "trial_id": 0,
    "origin": "new_capture",
    "rgb": "trial_000/rgb.png",
    "depth": "trial_000/depth_preview.png",
    "metric_depth": {
      "path": "trial_000/depth_mm.png",
      "scale_to_m": 0.001
    },
    "camera": {
      "intrinsics": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
      "camera_to_world": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    },
    "evaluator": {
      "seed": 42,
      "target_id": 0,
      "target_aliases": ["cup", "ceramic cup"],
      "objects": [
        {
          "name": "ceramic_cup",
          "category": "cup",
          "position": [0.45, 0, 0.67],
          "size": [0.04, 0.04, 0.045],
          "material": "ceramic",
          "fragility": 0.3,
          "affordance_type": "GRASPABLE_HANDLE"
        }
      ]
    }
  }
]
~~~

模型接收图像与任务指令。场景真值供评价器核对动作。接触像素按原始 RGB 分辨率定义，通过 `p_cam = z * inverse(K) * [u, v, 1]` 求相机坐标，再由 T 转换为世界坐标。接近方向采用世界坐标系单位向量。

场景对象与布局由输入清单提供，准备数据时需按论文物体表和任务定义核对，同时确认场景状态与 RGB-D 一致。入口检查任务分组、几何参数和文件有效性，完整任务集还依赖这一步数据构建。

本次 JSON 动作格式、提示词和 `temperature=0` 是补充实现的接口约定。论文给出了动作五元组，具体提示词和相机标定格式由本次代码明确。

论文报告的 INT4 权重和 FP8 KV cache 属于模型服务启动配置。后续运行需要同时归档 checkpoint revision、服务版本与启动参数，以核查精度和速度条件。HTTP 回复中的模型名用于识别响应模型，量化方式以服务端记录为准。

长程任务需要执行后更新观测，并明确排序物体与放置目标。当前 `--evaluate` 覆盖 SG/IT 单次抓取。LH 可以通过原有模式记录模型建议，完整闭环评价需要接入下一帧采集。

## CLIP 特征与检索评价

历史 116 条经验提供类别、可供性、抓取参数和解析成功标签。为每条经验关联有来源的参考 RGB，并准备 12 张查询 RGB，便可运行真实 CLIP 检索。

~~~bash
python reproducibility/iros2026/run_clip_retrieval.py --historical-bank reproducibility/iros2026/experience_bank_seed42.json --images /data/retrieval_images.json --check-inputs

python reproducibility/iros2026/run_clip_retrieval.py --historical-bank reproducibility/iros2026/experience_bank_seed42.json --images /data/retrieval_images.json --model /models/clip-vit-large-patch14 --device cuda --batch-size 8 --output /data/clip_eval_20261205.json
~~~

图像清单沿用 `reference_images` 与 `queries` 两组字段。每张图记录相对路径 `rgb`、`sha256` 和 `origin`。参考图另需经验 `exp_id` 和 `superclass`。查询另需 `id`、`category`、`superclass`、`affordance_type`、`material`、`fragility` 和 `region`。清单中的文件路径相对清单所在目录，来源可填写 `archived`、`new_render` 或 `new_capture`。

检索过程按论文使用以下参数。

1. 类别精确匹配得 1 分，同父类匹配得 0.5 分，保留最多 30 条候选。
2. 可供性得分由类型、材质、脆弱度、抓取区域组成，权重分别为 0.5、0.2、0.15、0.15，阈值为 0.3。
3. 融合类别、可供性与 CLIP 余弦相似度，权重分别为 0.2、0.4、0.4。失败经验得分乘以 0.7，最终返回前三条。
4. CLIP-Only 复用类别筛选，再按 CLIP 相似度排序。

查询对象属性由这份清单提供。后续可以接入 Qwen 属性提取，并单独记录识别误差。当前指标采用明确的属性匹配判据，输出说明 MRR 的相关性定义及截断位置 3，便于与已有存档口径核对。

输出还保存每条参考记录和查询的实际视觉向量、编码器配置及图像预处理设置。后续可直接用这些向量在 CPU 上核算余弦分数和排名。

旧版工程使用 OpenCLIP 的 `ViT-L-14` 与 `pretrained="openai"`。当前编码器使用同一模型系列的 `openai/clip-vit-large-patch14`。原稿未锁定模型 revision，实际运行应记录本地权重指纹。

## 输入材料与后续验证

12 月 5 日至 6 日的资料补查已保存 [输入资料索引](recovered_inputs_20261205/README.md)。其中包括一月的 12 条图像经验、后期 116 条经验与 29 张参考图及 12 张查询图、配有数值深度和相机参数的 YAM 观测，以及后期整系统的代表输入和记录。它们的原文件、来源及检查入口一并保留。

原论文解析主表所用的 116 条经验与参考 RGB 的逐条映射，及其 Qwen 主表对应的数值深度与相机标定，仍需进一步关联。已找回的后期资料有各自完整的输入和协议，见上述索引。

可使用有明确来源的新采集或新渲染输入完成后续验证，记录数据日期和生成方式。新一轮输出可以报告模型输入、动作与评价过程，并与历史解析记录进行方法层面对照。新增接口本身支持的是代码实现和后续评价能力，历史表格仍由其存档结果及同期记录追溯。

## 代码检查

在仓库根目录运行针对新增接口的离线回归。

~~~bash
python -m pytest -q tests/test_qwen_reconstruction.py tests/test_clip_reconstruction.py
~~~

历史审核包另有独立的只读校验入口。

~~~bash
python -B reproducibility/thesis-review-20261204/evidence/verify.py
~~~
