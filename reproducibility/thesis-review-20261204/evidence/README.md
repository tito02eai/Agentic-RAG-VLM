# Agentic RAG-VLM 原论文实验代码核验包

整理日期为 2026 年 12 月 4 日。此包保存《Agentic RAG-VLM: Affordance-Aware Retrieval-Augmented Generation with Self-Reflective Planning for Robotic Grasping》的历史解析仿真源码、结果、用于对照的论文原稿，以及后来整理的辅助代码。

## 从这里开始

1. 打开[六月归档的论文 PDF](paper_reference/IROS_manuscript.pdf)，在第 6 页查看表 II 和表 IV。
2. 阅读[论文逐项核对说明](review/论文与源码对照.md)。其中列出了每张表的结果文件、代码入口，以及实现与论文文字有差异的地方。
3. 在本目录打开终端，使用 Python 3.9 或更高版本运行 `python -B verify.py`。只需 Python 标准库，无需 GPU、模型或网络。程序先检查各文件的 SHA-256，从表 II 的 2,520 条记录重算各组成功率，并逐项对照当时终端打印的 84 个任务计数。随后检查表 III 的成功率与历版时间常量、表 IV 和表 V 的已有汇总、历史代码的 Git blob 及后导出经验库的来源。完整性检查包含包内文件名单，新输出可放到包外。
4. 阅读[历史主程序](historical_source/run_full_experiments.py)并对照[表 II 逐轮 JSON](historical_source/results/iros2026/ablation_results.json)。如需查看某个任务在各配置的成功次数，打开[逐任务统计](review/table_ii_by_task.tsv)。该表由本次整理计数生成，每格的分母均为 30。

## 目录导览

| 目录或文件 | 内容与来源 |
|---|---|
| [historical_source](historical_source/) | 从 Trae 仓库提交 `c808f0f` 的 Git 对象逐字节导出的 125 个受版本管理文件，其中 67 个为 Python 文件。包含根目录的解析实验主程序、抓取和检索工程模块、量化脚本、同期 LaTeX、配置与记录。历史 README 也按原件保留，其中的实验说法应结合本次核对说明阅读。 |
| [historical_source/results/iros2026](historical_source/results/iros2026/) | 历史结果目录，16 个 JSON，另有生成的 LaTeX 表。主消融结果为 `ablation_results.json`。单独执行产生的 `sota_results.json`、五轮重复统计和自动导出的表格各有自己的口径。 |
| [paper_reference](paper_reference/) | 六月论文归档中的 PDF、arXiv LaTeX 源包及从包中直接取出的正文。原稿包内含参考文献编译文件、模板和五张插图。用于页码和数字核对。早期 Git 稿另存于 `historical_source/paper/`。 |
| [provenance](provenance/) | Git 提交历史离线包、每个历史文件的 Git blob 与 SHA-256、各附加文件的来源、两处文稿插图的对照哈希，21 次编辑器保存的主程序版本、[2 月 25 日主批次终端输出](provenance/run_history/解析主批次_终端摘录.json)和[表 III 汇总的生成记录](provenance/table_iii_history/provenance.json)。 |
| [later_reconstruction/experience_bank](later_reconstruction/experience_bank/) | 12 月 3 日按既有生成器重新导出的 116 条经验、当次验证记录和导出工具。可查看每条经验的属性与向量。 |
| [later_reconstruction/model_interfaces](later_reconstruction/model_interfaces/) | 12 月 3 日已存在的 Qwen / CLIP 对照入口、所需本地模块、协议与许可证。用于阅读后来如何按论文协议接入模型。 |
| [verify.py](verify.py)、[SHA256SUMS.json](SHA256SUMS.json) | 12 月 4 日的离线核验工具和文件清单。清单覆盖同包全部普通文件，清单本身除外。 |

## 历史版本如何核对

Trae 本地仓库的 `c808f0f` 和从 LAMA-VLM 备份恢复的 Git 对象库均保存了同一个三月源码树。四月提交 `4f88288` 保留了同一实验入口和完整的 `results/iros2026` 树。两次快照的差异是根 README 改动与 `paper/` 的删除。可查[提交关系](provenance/commit_lineage.json)、[逐文件清单](provenance/git_files.json)及[编辑器存档索引](provenance/editor/save_index.json)。

- 主程序的 Git blob 为 `9179562fb4d99428e09e7d348661161ab2764ae1`，Git 原始字节的 SHA-256 为 `cb95c570452abe0343766fb25aae95d651965f24519d66d1d1cd7e50bc3f2740`。
- [编辑器最后一份主程序](provenance/editor/IX67.py)的本地保存时间为 2026 年 2 月 25 日 16:28:46（北京时间）。仅将 Windows 换行统一为 LF，文件内容便与上述 Git blob 一致。同日[16:29:09 的运行摘要](historical_source/results/iros2026/all_results_20260225_162909.json)列有消融、场景图和检索三个实验。这是两个独立位置留下的时间线线索。
- 异地查看 Git 对象可使用包内四次历史提交。若已安装 Git，可在解压目录执行以下命令。新建的检查目录位于本包外，`git show` 读取三月快照中的原始文件。

```powershell
git clone --bare ./provenance/historical-commits.bundle ../rag-history-check.git
git --git-dir=../rag-history-check.git rev-parse c808f0f:run_full_experiments.py
git --git-dir=../rag-history-check.git rev-parse 4f88288:results/iros2026
```

这里的“完整”限于指定提交的受版本管理文件。对应匿名投稿链接的精确提交 `2a2c1f5` 尚未从现有对象库找回。当前包可以审阅历史实现、核对记录与论文数字。真实视觉模型的逐轮调用、原始视觉输入、部分具体场景与计时的留存情况详见[论文与源码对照](review/论文与源码对照.md)。本次整理没有启动实验、训练、仿真或模型推理。
