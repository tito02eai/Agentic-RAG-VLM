# 后续重建材料

这里收录 2026 年 12 月 3 日已经存在的两组材料。历史源码和原始结果位于上一级的 [historical_source](../historical_source/)。本文列出的模型入口可用于准备将来的独立复现。

- [经验库导出](experience_bank/experience_bank_seed42.json)由历史生成器在种子 42 下导出。[verification.json](experience_bank/verification.json)记有当时的文件哈希、NumPy 版本、成功标签分布，以及与历史检索汇总的比较。[导出工具](experience_bank/verify_and_export_kb.py)可传入显式的 `--source` 与 `--output`。本包的历史入口位于 `historical_source/run_full_experiments.py`，输出应使用包外新目录。12 月 3 日报告还记录另一批 108 条经验，当前包仅收录与主表有关的 116 条导出。
- [Qwen 接口](model_interfaces/run_qwen_only.py)读取带出处的 RGB 与配准深度清单，通过本地服务获得动作建议并记录响应。该入口止于动作建议，未连接产生表 II 的全套场景推进和评分。
- [CLIP 接口](model_interfaces/run_clip_retrieval.py)接收 116 条经验的参考图映射、独立的 12 张查询图和本地 CLIP 权重。所需原图清单还未找回。随包收录两个接口所用的本地 Python 模块与许可证。模型权重另行管理。
- [论文任务协议](model_interfaces/paper_protocol.json)是 12 月 3 日根据正文整理的任务定义和差异说明。原始试次 ID 以历史 JSON 为准。

两个接口仅检查过命令行帮助与模块加载。本次没有调用模型、构造观测或生成实验结果。
