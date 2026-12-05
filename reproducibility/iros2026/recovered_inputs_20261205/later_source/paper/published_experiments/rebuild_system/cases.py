"""Figure-5-style evidence from actual consumed inputs and receipts, not a simulated video."""
from common import HERE,read
from repetitions import path

def main():
    d=path(0); rows=read(d/"episodes.json"); info=read(d/"observations.json"); states=read(d/"states.json")
    directory={s["id"]:s for s in states}; full=[r for r in rows if r["mode"]=="full"]
    lookup={(r["id"],r["mode"]):r for r in rows}
    selections=[("SG：首次抓取成功","SG",lambda r:r["success"] and len(r["steps"][0]["attempts"])==1,"no_retrieval"),
                ("IT：首次失败后恢复","IT",lambda r:r["success"] and not lookup[r["id"],"no_recovery"]["success"],"no_recovery"),
                ("LH：同回合复用经验","LH",lambda r:r["success"] and any(s["memory_source"] for s in r["steps"]),"no_memory"),
                ("边界：恢复仍然失败","",lambda r:not r["success"],"heuristic")]
    lines=["# 代表性执行记录（对应原文 Fig. 5 的展示目的）","",
           "来自第一批锁定初态；每类取日志遇到的第一个符合该条件的回合，不代表该类频率。图是规划器真正读到的场景，动作与成败是解析仿真回执；不是机器人运动录像。",""]
    for name,cat,predicate,control in selections:
        r=next((x for x in full if x["id"].startswith(cat) and predicate(x)),None)
        lines.append("## "+name)
        if r is None:lines+=["","本批没有符合条件的回合。",""];continue
        c=lookup[r["id"],control];src=directory[r["id"]]
        lines+=["",f"初态 `{src['id']}`，种子 {src['seed']}。完整：{'完成' if r['success'] else '未完成'}；同初态 `{control}`：{'完成' if c['success'] else '未完成'}。",""]
        for i,step in enumerate(r["steps"],1):
            k=step["key"]; o=info[k]
            lines += [f"第 {i} 件：`{o['target']}`；记忆来源：`{step['memory_source'] or '无'}`。",
                      "",f"![输入图：{o['target']}](evidence/paired_v1/images/{k}.png)","",
                      "| 尝试 | 抓法 | 力 / N | 净空 / mm | 回执 | 恢复分支 |","| ---: | --- | ---: | ---: | --- | --- |"]
            for n,a in enumerate(step["attempts"],1):
                lines.append(f"| {n} | {a['skill']} | {a['force_n']:.1f} | {1000*a['gap_m']:.1f} | {a['failure'] or '通过'} | {a.get('response','无')} |")
            lines.append("")
    with (HERE/"代表回合.md").open("x") as fp:fp.write("\n".join(lines)+"\n")

if __name__=="__main__":main()
