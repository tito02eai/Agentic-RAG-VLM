"""Generate the human-readable result using actual per-episode outcomes only."""
from collections import Counter
from pathlib import Path
from common import BANK,C,HERE,ROOT,read,save,sha
from repetitions import path

def main():
    d=path(0); primary=read(d/"summary.json"); rows=read(d/"episodes.json")
    by={(r["id"],r["mode"]):r for r in rows}; full=[r for r in rows if r["mode"]=="full"]
    five=read(HERE/"evidence/five_runs.json"); names=["完整","无恢复","无会话记忆","无场景图","启发式","无经验检索","纯 VLM"]
    lines=["# 重新实施的实验结果","","以下数字来自新建解析环境，不是历史数据。原文转录和新实验是两份不同材料。","",
           "## 整系统：同初态七组配对（Table II 对应）","",
           "| 组别 | 单抓 | 交互 | 长程 | 本批总体 | 五批平均（样本标准差，百分点） |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode,name in zip(C["modes"],names):
        r=primary["table_ii"][mode]; a=five["repeat_statistics"][mode]
        f=lambda cat: f"{r[cat]['success']}/{r[cat]['n']}"
        lines.append(f"| {name} | {f('SG')} | {f('IT')} | {f('LH')} | {f('all')}（{100*r['all']['success']/360:.1f}%） | {a['mean_percent']:.1f}%（{a['sample_sd_pp']:.1f}） |")
    lines+=["","完整方案五批分别完成："+ "、".join(f"{x['full']}/360" for x in five["completed_per_360"])+"。",
           "每批各方法共用同一批初态。不把算法间的重复评价算作新的独立初态。","",
           "## 恢复（Table III 对应）","","| 类别 | 均成功 | 仅开启恢复成功 | 仅关闭恢复成功 | 均失败 | 无恢复/有恢复的总尝试数 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for cat in ["SG","IT","LH"]:
        p=primary["table_iii_pairs"][cat];tab=primary["table_ii"]
        lines.append(f"| {cat} | {p.get('both',0)} | {p.get('rescued',0)} | {p.get('lost',0)} | {p.get('neither',0)} | {tab['no_recovery'][cat]['attempts']} / {tab['full'][cat]['attempts']} |")
    lines+=["","在这个实现中，成功后不会重试，且失败前两臂完全相同，所以恢复不造成“已成功再改坏”是设计性质，不是对其他框架的实证保证。"]
    timing=sorted(d.glob("warm_online_*_per_task.json"))
    for t in timing:
        r=read(t);lines+=["",f"独立在线热计时：[原始时间及终局]({t.relative_to(HERE)})。每格为完成数/回合数、平均秒。","",
             "| 类别 | 无恢复 | 有恢复 |","| --- | ---: | ---: |"]
        for cat in ["SG","IT","LH"]:
            def value(m):
                v=r["stats"][m][cat];return f"{v['success']}/{v['n']}，{v['mean_wall_s']:.3f} s"
            lines.append(f"| {cat} | {value('no_recovery')} | {value('full')} |")
        lines.append("含读图、重新做 CLIP、检索、单样本 Qwen 前向、几何核验及判分。相机渲染和模型装载不计，不是原 RTX 5090 的单次试验耗时。")
    lines+=["","## 检索（Table IV 对应）","",
           "| 方法 | 首选相关 | 前三至少一条相关 | 前三相关槽数 | 首选同目录可供性类型 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    ranks=read(BANK/"results.json")["metrics_all_queries"]
    attrs=read(HERE/"evidence/retrieval_metrics.json")["totals"]
    for k,v in ranks.items():
        lines.append(f"| {k} | {v['top1_hits']}/12 | {v['hit_at3_count']}/12 | {attrs[k]['relevant_slots']}/36 | {attrs[k]['top1_same_catalog_affordance']}/12 |")
    lines+=["","相关性来自独立的 Panda 试提；同目录属性只是标签一致，不当作功能验证。",
           "","**另一次与原表样本数对齐的检索试验**：116 条物理试提经验，对 12 个新姿态查询。追加的 20 次建库试提、48 次查询试提含失败均保留。[经验库](evidence/retrieval_116/experience116.json) · [逐查询排名](evidence/retrieval_116/results.json)。它不是上面五批主任务所用的 96 条库，不可拼接。",
           "","| 方法（116 条库） | P@1 | Hit@3 | 准确相关槽数 | MRR | 首选同目录可供性 |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    extra=read(HERE/"evidence/retrieval_116/results.json")
    for name,v in extra["totals"].items():
        lines.append(f"| {name} | {v['top1']}/12 | {v['hit3']}/12 | {v['slots3']}/36 | {v['reciprocal_rank']/12:.3f} | {v['catalog_type_match']}/12 |")
    lines+=[
           "","## 场景图（Table V 对应）","","| 组别 | 交互任务完成 | 全程满足约束 |","| --- | ---: | ---: |"]
    for m,label in [("no_graph","无图"),("sg_readonly","只读关系"),("full","关系与控制约束")]:
        r=primary["table_v"][m]["IT"];lines.append(f"| {label} | {r['success']}/120 | {r['all_constraints']}/120 |")
    lines+=["","## 辅助分布变化探针（V-F）","", "全系统，首批："+"；".join(f"{k}：{v}/30" for k,v in primary["ood"].items())+"。",
           "ID 与 Near 是木块，Far 只有一个新类别圆盘。不能以这个单类探针替代广泛的 OOD 泛化证据。","","## 哪些差异值得解释",""]
    for m,label in zip(C["modes"][1:],names[1:]):
        gain=sum(r["success"] and not by[r["id"],m]["success"] for r in full)
        loss=sum(not r["success"] and by[r["id"],m]["success"] for r in full)
        lines.append(f"- 完整方案对{label}：仅完整成功 {gain}，仅对照成功 {loss}，净差 {gain-loss:+d}/360。")
    v=read(d/"vlm.json");policy=v["rows"]
    main_keys=[k for k in policy if not k.startswith("OOD")]
    switched=sum(policy[k]["both"]["choice"]!=policy[k]["graph"]["choice"] for k in main_keys)
    delta=[a["full"]-a["no_retrieval"] for a in five["completed_per_360"]]
    raw=[r for k in main_keys for r in policy[k].values()]
    agreed=sum(r["unrestricted_top_token"]==v["letter_tokens"][r["choice"]] for r in raw)
    lines+=["",f"四选一限制与模型全词表下一 token 首选一致 {agreed}/{len(raw)} 次（第一批主任务画面及四种提示）。这不意味着自由生成长计划会产生相同的动作。",
        f"在主任务预先生成的 {len(main_keys)} 个阶段画面上，保持关系提示不变，加入经验卡改变模型首选抓法 {switched} 次。这是固定输入反事实对比，包括在线未到达的长程后缀，不是救回回合数。",
        "五批的完整方案减去无检索方案（每批 360 回合）分别为："+ "、".join(f"{v:+d}" for v in delta)+"。"
        "这组对照不能单凭完整系统的绝对分数证明 HAA 的整系统收益。",
        "恢复组相比单次尝试组有额外行动机会；没有同样尝试次数的盲重试对照，不能把差值全归给反思策略。"]
    terms=Counter(r["steps"][-1]["attempts"][-1]["failure"] for r in full if not r["success"])
    lines+=["","首批完整方案的终止原因（仅失败回合的最后一次判据，不等于总事故频率）："+
            "，".join(f"{k} {v}" for k,v in terms.most_common())+"。","",
           "代表回合按编号选取，不人工挑选最像原文的画面：",""]
    cats={"首个单抓成功":lambda r:r["id"].startswith("SG") and r["success"],
          "首个恢复救回":lambda r:r["success"] and not by[r["id"],"no_recovery"]["success"],
          "首个记忆实际命中":lambda r:any(v["memory_source"] for v in r["steps"]),
          "首个整任务失败":lambda r:not r["success"]}
    for label,rule in cats.items():
        r=next((v for v in full if rule(v)),None)
        if not r: lines.append(f"- {label}：本批未出现。");continue
        k=r["steps"][0]["key"]
        lines.append(f"- {label}：[初始图](evidence/paired_v1/images/{k}.png)，回合 `{r['id']}`，完成 {len(r['completed'])} 件。")
    lines+=["","逐回合证据：[初态](evidence/paired_v1/states.json)、[真实模型提案和提示](evidence/paired_v1/vlm.json)、[主实验动作与判分](evidence/paired_v1/episodes.json)、[五组种子及均值](evidence/five_runs.json)。",
           "不能用这些数字补填历史日志、宣称真机效果，或把一批与 78.3% 的数值距离本身作为复现成功的标准。"]
    with (HERE/"结果.md").open("x") as f:f.write("\n".join(lines)+"\n")
    deps=[ROOT/"agentic_rag_vlm"/(n+".py") for n in ["experience","retrieval","visual","quality","recovery","memory"]]
    files=list(HERE.glob("*.py"))+list(HERE.glob("*.json"))+deps+[p for p in (HERE/"evidence").rglob("*") if p.is_file() and p.name!="manifest.json"]
    save(HERE/"evidence/manifest.json",{str(p.relative_to(ROOT)):sha(p) for p in sorted(files)})

if __name__=="__main__":main()
