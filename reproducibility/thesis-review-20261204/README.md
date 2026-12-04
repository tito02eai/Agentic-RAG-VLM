# Agentic RAG-VLM 毕设源码审核材料

本目录归档 2026 年 12 月 4 日整理的历史解析仿真实验材料。可从[源码审核索引](源码审核索引.md)逐表定位论文、程序、逐轮记录和当时的终端输出。[实验章节建议稿](毕设实验章节建议稿.md)按历史程序实际执行的策略说明结果。

## 下载与离线核验

[下载完整 ZIP](Agentic-RAG-VLM_%E6%AF%95%E8%AE%BE%E5%AE%A1%E6%A0%B8%E6%9D%90%E6%96%99_20261204.zip?raw=1) · [下载 ZIP 的 SHA-256 校验值](Agentic-RAG-VLM_%E6%AF%95%E8%AE%BE%E5%AE%A1%E6%A0%B8%E6%9D%90%E6%96%99_20261204.zip.sha256)

解压 ZIP 后，在包含 `evidence` 的目录运行下列命令。直接克隆仓库的读者也可在当前目录运行。需要 Python 3.9 或更高版本，仅使用标准库。

```bash
python -B evidence/verify.py
```

核验程序检查历史文件的 SHA-256，从表 II 的 2,520 条存档记录重算七组成功率，并与当时终端的 84 项逐任务统计对照。本次整理只核查已有记录。主表的解析策略、表 IV 的合成特征，以及缺少逐轮计时的项目在[论文与源码对照](evidence/review/论文与源码对照.md)中逐项说明。

## 材料目录

| 入口 | 内容 |
| --- | --- |
| [历史源码](evidence/historical_source/) | 提交 `c808f0f` 的 125 个受版本管理文件，含实验主程序和结果。 |
| [原论文](evidence/paper_reference/) | 供逐表核查的论文 PDF、LaTeX 和原稿源包。 |
| [来源记录](evidence/provenance/) | 历史提交、编辑器快照、终端摘录和文件指纹。 |
| [对应关系](evidence/review/) | 逐表核对、表 II 的任务计数和结果适用范围。 |
| [后续整理材料](evidence/later_reconstruction/) | 2026 年 12 月整理的经验库导出与模型接口，保留各自的来源和日期。 |
