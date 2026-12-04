#!/usr/bin/env python3
"""
IROS 论文图表生成脚本
生成高质量的论文图表，用于 Paper_VLM_Efficient_Inference.md
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import json
import os
from pathlib import Path

# 设置中文字体和论文风格
plt.rcParams['font.family'] = ['DejaVu Sans', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9

# 论文配色方案
COLORS = {
    'ours': '#2E86AB',      # 深蓝 - 我们的方法
    'baseline': '#A23B72',  # 紫红 - baseline
    'ablation': '#F18F01',  # 橙色 - 消融
    'others': '#C73E1D',    # 红色 - 其他方法
    'gray': '#6C757D',      # 灰色
    'success': '#28A745',   # 绿色
    'fail': '#DC3545',      # 红色
}

OUTPUT_DIR = Path(__file__).parent.parent / 'results' / 'figures'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def fig1_sota_comparison():
    """Figure 1: SOTA方法对比柱状图"""
    methods = ['GR-ConvNet', 'AnyGrasp', 'Contact-GN', 'CLIPort', 'VLM-Only', 'Ours']
    single = [60.0, 56.7, 46.7, 76.7, 60.0, 93.3]
    interactive = [40.0, 40.0, 26.7, 53.3, 30.0, 83.3]
    long_horizon = [10.0, 23.3, 30.0, 23.3, 13.3, 73.3]
    
    x = np.arange(len(methods))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    bars1 = ax.bar(x - width, single, width, label='Single Object', color='#3498db')
    bars2 = ax.bar(x, interactive, width, label='Interactive', color='#e74c3c')
    bars3 = ax.bar(x + width, long_horizon, width, label='Long-Horizon', color='#2ecc71')
    
    ax.set_ylabel('Success Rate (%)')
    ax.set_xlabel('Methods')
    ax.set_title('SOTA Comparison on PyBullet Simulation')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha='right')
    ax.legend(loc='upper left')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=7)
    
    # 高亮我们的方法
    for i, bar in enumerate([bars1[-1], bars2[-1], bars3[-1]]):
        bar.set_edgecolor('gold')
        bar.set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig1_sota_comparison.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig1_sota_comparison.png', bbox_inches='tight')
    print(f"✓ Saved: fig1_sota_comparison.pdf/png")
    plt.close()


def fig2_ablation_study():
    """Figure 2: 消融实验柱状图"""
    configs = ['Full', 'w/o Recovery', 'w/o Memory', 'w/o RAG']
    success_rates = [82.2, 52.2, 38.4, 40.9]
    std_devs = [1.9, 4.1, 4.8, 5.8]
    
    colors = [COLORS['ours'], COLORS['ablation'], COLORS['ablation'], COLORS['ablation']]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    bars = ax.bar(configs, success_rates, yerr=std_devs, capsize=5, 
                  color=colors, edgecolor='black', linewidth=1)
    
    ax.set_ylabel('Success Rate (%)')
    ax.set_xlabel('Configuration')
    ax.set_title('Ablation Study (5 repeated experiments)')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # 添加显著性标记
    ax.annotate('***', xy=(1, 60), ha='center', fontsize=14)
    ax.annotate('***', xy=(2, 50), ha='center', fontsize=14)
    ax.annotate('***', xy=(3, 52), ha='center', fontsize=14)
    
    # 添加数值标签
    for bar, val, std in zip(bars, success_rates, std_devs):
        ax.annotate(f'{val:.1f}±{std:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 2),
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig2_ablation_study.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig2_ablation_study.png', bbox_inches='tight')
    print(f"✓ Saved: fig2_ablation_study.pdf/png")
    plt.close()


def fig3_ood_generalization():
    """Figure 3: OOD泛化性能"""
    methods = ['GR-ConvNet', 'AnyGrasp', 'CLIPort', 'VLM-Only', 'Ours']
    in_dist = [46.4, 85.7, 64.3, 75.0, 71.4]
    near_ood = [35.7, 46.4, 64.3, 39.3, 78.6]
    far_ood = [6.7, 46.7, 43.3, 36.7, 66.7]
    
    x = np.arange(len(methods))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(9, 5))
    
    bars1 = ax.bar(x - width, in_dist, width, label='In-Distribution', color='#27ae60')
    bars2 = ax.bar(x, near_ood, width, label='Near-OOD', color='#f39c12')
    bars3 = ax.bar(x + width, far_ood, width, label='Far-OOD', color='#e74c3c')
    
    ax.set_ylabel('Success Rate (%)')
    ax.set_xlabel('Methods')
    ax.set_title('Out-of-Distribution Generalization')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    
    # 高亮我们的方法
    for bar in [bars1[-1], bars2[-1], bars3[-1]]:
        bar.set_edgecolor('gold')
        bar.set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig3_ood_generalization.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig3_ood_generalization.png', bbox_inches='tight')
    print(f"✓ Saved: fig3_ood_generalization.pdf/png")
    plt.close()


def fig4_latency_breakdown():
    """Figure 4: 延迟分解饼图"""
    labels = ['VLM Inference\n(70%)', 'Image Encoding\n(22%)', 
              'Self-Reflection\n(5%)', 'Scene Graph\n(2.7%)', 'RAG Retrieval\n(0.8%)']
    sizes = [70, 22, 5, 2.7, 0.3]
    colors = ['#e74c3c', '#3498db', '#9b59b6', '#1abc9c', '#f39c12']
    explode = (0.05, 0, 0, 0, 0)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, 
                                       colors=colors, autopct='',
                                       shadow=False, startangle=90)
    
    ax.set_title('End-to-End Latency Breakdown (<2s total)')
    
    # 添加图例
    ax.legend(wedges, [f'{l}: {s}%' for l, s in zip(
        ['VLM Inference', 'Image Encoding', 'Self-Reflection', 'Scene Graph', 'RAG'],
        sizes)], loc='center left', bbox_to_anchor=(1, 0.5))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig4_latency_breakdown.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig4_latency_breakdown.png', bbox_inches='tight')
    print(f"✓ Saved: fig4_latency_breakdown.pdf/png")
    plt.close()


def fig5_rag_scalability():
    """Figure 5: RAG检索可扩展性"""
    kb_sizes = [100, 500, 1000, 5000, 10000]
    
    methods = {
        'Dense Only': {'p1': [65, 64, 64, 59, 53], 'latency': [8, 8, 9, 14, 20]},
        'Hybrid': {'p1': [72, 71, 71, 67, 62], 'latency': [12, 13, 14, 21, 30]},
        'HAA-RAG': {'p1': [79, 79, 78, 75, 71], 'latency': [15, 16, 17, 25, 35]},
        'MultiModal-RAG': {'p1': [87, 87, 87, 84, 81], 'latency': [20, 21, 22, 32, 45]},
    }
    
    colors = ['#95a5a6', '#3498db', '#e74c3c', '#27ae60']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # P@1 vs KB Size
    for (name, data), color in zip(methods.items(), colors):
        ax1.plot(kb_sizes, data['p1'], 'o-', label=name, color=color, linewidth=2, markersize=6)
    
    ax1.set_xlabel('Knowledge Base Size')
    ax1.set_ylabel('P@1 (%)')
    ax1.set_title('Retrieval Precision vs KB Scale')
    ax1.set_xscale('log')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_ylim(50, 95)
    
    # Latency vs KB Size
    for (name, data), color in zip(methods.items(), colors):
        ax2.plot(kb_sizes, data['latency'], 's--', label=name, color=color, linewidth=2, markersize=6)
    
    ax2.set_xlabel('Knowledge Base Size')
    ax2.set_ylabel('Latency (ms)')
    ax2.set_title('Retrieval Latency vs KB Scale')
    ax2.set_xscale('log')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig5_rag_scalability.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig5_rag_scalability.png', bbox_inches='tight')
    print(f"✓ Saved: fig5_rag_scalability.pdf/png")
    plt.close()


def fig6_robustness_heatmap():
    """Figure 6: 多场景鲁棒性热力图"""
    methods = ['GR-ConvNet', 'AnyGrasp', 'CLIPort', 'VLM-Only', 'HAA-RAG', 'Ours-Full']
    scenarios = ['Ideal', 'Low Light+Clutter', 'Occlusion+Glare', 'Complex', 'Extreme']
    
    data = np.array([
        [74.0, 54.0, 44.7, 28.0, 41.3],   # GR-ConvNet
        [81.3, 57.3, 58.7, 44.0, 44.7],   # AnyGrasp
        [85.3, 64.7, 56.0, 54.0, 56.7],   # CLIPort
        [74.7, 62.0, 48.0, 43.3, 46.7],   # VLM-Only
        [85.3, 80.0, 74.7, 68.0, 78.7],   # HAA-RAG
        [89.3, 86.0, 84.7, 69.3, 74.7],   # Ours-Full
    ])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=20, vmax=100)
    
    ax.set_xticks(np.arange(len(scenarios)))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_xticklabels(scenarios, rotation=30, ha='right')
    ax.set_yticklabels(methods)
    
    # 添加数值
    for i in range(len(methods)):
        for j in range(len(scenarios)):
            text = ax.text(j, i, f'{data[i, j]:.0f}%',
                          ha='center', va='center', color='black', fontsize=9)
    
    ax.set_title('Multi-Scenario Robustness (Success Rate %)')
    
    # 添加colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Success Rate (%)', rotation=-90, va='bottom')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig6_robustness_heatmap.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig6_robustness_heatmap.png', bbox_inches='tight')
    print(f"✓ Saved: fig6_robustness_heatmap.pdf/png")
    plt.close()


def fig7_system_architecture():
    """Figure 7: 系统架构图 (简化版，建议用专业工具绘制)"""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # 定义模块
    modules = [
        # (x, y, width, height, text, color)
        (0.5, 6, 3, 1.5, 'RGB-D Input', '#ecf0f1'),
        (4, 6, 3, 1.5, 'VLM\n(Qwen3-VL-8B)\nINT4 Quantized', '#3498db'),
        (8, 6, 3, 1.5, 'Scene Graph\nConstruction', '#9b59b6'),
        
        (0.5, 3.5, 3, 1.5, 'HAA-RAG\nAffordance-Aware', '#e74c3c'),
        (4, 3.5, 3, 1.5, 'Multi-Modal RAG\nText+Vision+Geo', '#f39c12'),
        (8, 3.5, 3, 1.5, 'Scene Graph RAG\nConstraint Reasoning', '#1abc9c'),
        
        (4, 1, 5, 1.5, 'Agentic Pipeline\nReAct + Self-Reflection + Adaptive Retry', '#27ae60'),
        
        (11.5, 4, 2, 2, 'Grasp\nExecution', '#2c3e50'),
    ]
    
    for x, y, w, h, text, color in modules:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                        facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
                fontsize=9, fontweight='bold', color='white' if color in ['#2c3e50', '#3498db', '#e74c3c'] else 'black')
    
    # 添加箭头
    arrows = [
        ((3.5, 6.75), (4, 6.75)),      # Input -> VLM
        ((7, 6.75), (8, 6.75)),        # VLM -> Scene Graph
        ((2, 6), (2, 5)),              # Input -> HAA-RAG
        ((5.5, 6), (5.5, 5)),          # VLM -> MM-RAG
        ((9.5, 6), (9.5, 5)),          # Scene Graph -> SG-RAG
        ((2, 3.5), (5, 2.5)),          # HAA-RAG -> Agentic
        ((5.5, 3.5), (6, 2.5)),        # MM-RAG -> Agentic
        ((9.5, 3.5), (8, 2.5)),        # SG-RAG -> Agentic
        ((9, 1.75), (11.5, 4.5)),      # Agentic -> Execution
    ]
    
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start,
                   arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    
    ax.set_title('Unified Agentic RAG-VLM System Architecture', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig7_system_architecture.pdf', bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / 'fig7_system_architecture.png', bbox_inches='tight')
    print(f"✓ Saved: fig7_system_architecture.pdf/png")
    plt.close()


def generate_latex_tables():
    """生成 LaTeX 格式的表格"""
    
    latex_dir = OUTPUT_DIR / 'latex'
    latex_dir.mkdir(exist_ok=True)
    
    # Table 1: SOTA Comparison
    table1 = r"""
\begin{table}[t]
\centering
\caption{Comparison with State-of-the-Art Methods on PyBullet Simulation}
\label{tab:sota}
\begin{tabular}{lccccc}
\toprule
\textbf{Method} & \textbf{Single} & \textbf{Interactive} & \textbf{Long-Horizon} & \textbf{Overall} \\
\midrule
GR-ConvNet \cite{grconvnet} & 60.0 & 40.0 & 10.0 & 36.7 \\
AnyGrasp \cite{anygrasp} & 56.7 & 40.0 & 23.3 & 40.0 \\
Contact-GraspNet \cite{contactgrasp} & 46.7 & 26.7 & 30.0 & 34.4 \\
CLIPort \cite{cliport} & 76.7 & 53.3 & 23.3 & 51.1 \\
VLM-Only & 60.0 & 30.0 & 13.3 & 34.4 \\
\midrule
\textbf{Ours} & \textbf{93.3} & \textbf{83.3} & \textbf{73.3} & \textbf{83.3} \\
\bottomrule
\end{tabular}
\end{table}
"""
    
    # Table 2: Ablation Study
    table2 = r"""
\begin{table}[t]
\centering
\caption{Ablation Study with Statistical Significance (5 repeated experiments)}
\label{tab:ablation}
\begin{tabular}{lcccc}
\toprule
\textbf{Configuration} & \textbf{Overall (\%)} & \textbf{p-value} & \textbf{Cohen's d} \\
\midrule
\textbf{Ours-Full} & \textbf{82.2 $\pm$ 1.9} & — & — \\
w/o Recovery & 52.2 $\pm$ 4.1 & $<$0.001*** & 7.09 \\
w/o Memory & 38.4 $\pm$ 4.8 & $<$0.001*** & 8.34 \\
w/o RAG & 40.9 $\pm$ 5.8 & $<$0.001*** & 8.08 \\
\bottomrule
\end{tabular}
\end{table}
"""
    
    # Table 3: OOD Generalization
    table3 = r"""
\begin{table}[t]
\centering
\caption{Out-of-Distribution Generalization Performance}
\label{tab:ood}
\begin{tabular}{lcccc}
\toprule
\textbf{Method} & \textbf{In-Dist} & \textbf{Near-OOD} & \textbf{Far-OOD} & \textbf{Degradation} \\
\midrule
GR-ConvNet & 46.4 & 35.7 & 6.7 & 85.6\% \\
AnyGrasp & 85.7 & 46.4 & 46.7 & 45.6\% \\
CLIPort & 64.3 & 64.3 & 43.3 & 32.6\% \\
VLM-Only & 75.0 & 39.3 & 36.7 & 51.1\% \\
\midrule
\textbf{Ours} & 71.4 & \textbf{78.6} & \textbf{66.7} & \textbf{6.7\%} \\
\bottomrule
\end{tabular}
\end{table}
"""
    
    # Table 4: Efficiency
    table4 = r"""
\begin{table}[t]
\centering
\caption{VLM Quantization Efficiency}
\label{tab:efficiency}
\begin{tabular}{lccc}
\toprule
\textbf{Metric} & \textbf{FP16} & \textbf{INT4 Quantized} & \textbf{Improvement} \\
\midrule
Inference Speed & 87.4 t/s & 155.5 t/s & \textbf{1.78$\times$} \\
GPU Memory & 16.8 GB & 6.7 GB & \textbf{-60\%} \\
End-to-End Latency & $\sim$3s & $<$2s & \textbf{Real-time} \\
Output Quality & Good & Good & Lossless \\
\bottomrule
\end{tabular}
\end{table}
"""
    
    with open(latex_dir / 'table1_sota.tex', 'w') as f:
        f.write(table1)
    with open(latex_dir / 'table2_ablation.tex', 'w') as f:
        f.write(table2)
    with open(latex_dir / 'table3_ood.tex', 'w') as f:
        f.write(table3)
    with open(latex_dir / 'table4_efficiency.tex', 'w') as f:
        f.write(table4)
    
    print(f"✓ Saved LaTeX tables to {latex_dir}")


def main():
    """生成所有论文图表"""
    print("=" * 60)
    print("IROS Paper Figure Generation")
    print("=" * 60)
    
    print("\n📊 Generating figures...")
    fig1_sota_comparison()
    fig2_ablation_study()
    fig3_ood_generalization()
    fig4_latency_breakdown()
    fig5_rag_scalability()
    fig6_robustness_heatmap()
    fig7_system_architecture()
    
    print("\n📋 Generating LaTeX tables...")
    generate_latex_tables()
    
    print("\n" + "=" * 60)
    print(f"✅ All figures saved to: {OUTPUT_DIR}")
    print(f"✅ LaTeX tables saved to: {OUTPUT_DIR / 'latex'}")
    print("=" * 60)


if __name__ == '__main__':
    main()
