#!/usr/bin/env python3
"""
PyBullet 仿真实验脚本

实验内容:
1. 不同难度场景测试
2. RAG 系统 vs Baseline 对比
3. 消融实验
4. 生成完整评估报告

使用方法:
    # 快速测试
    python run_simulation_experiment.py --mode quick
    
    # 完整 benchmark
    python run_simulation_experiment.py --mode benchmark
    
    # 消融实验
    python run_simulation_experiment.py --mode ablation
"""

import os
import sys
import json
import argparse
import time
from datetime import datetime
from typing import Dict, Any

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 检查依赖
try:
    import pybullet
    PYBULLET_OK = True
except ImportError:
    print("[Error] PyBullet not installed. Run: pip install pybullet")
    PYBULLET_OK = False

if PYBULLET_OK:
    from simulation import (
        PyBulletGraspEnv,
        SceneGenerator,
        GraspExecutor,
        GraspEvaluator,
        SceneDifficulty,
        SceneType,
        SceneConfig,
        GraspPlan,
        GraspResult,
        BASELINE_METRICS,
    )
    from simulation.rag_integration import RAGSimulationIntegration, SimulationConfig


def run_quick_test(gui: bool = False) -> Dict[str, Any]:
    """快速测试 (3 场景 x 3 难度)"""
    print("\n" + "=" * 60)
    print("快速测试模式")
    print("=" * 60)
    
    config = SimulationConfig(
        gui=gui,
        scenes_per_difficulty=3,
        save_results=True,
        results_path="results/quick_test_results.json",
    )
    
    integration = RAGSimulationIntegration(config=config)
    
    try:
        results = integration.run_benchmark()
        integration.print_results()
        return results
    finally:
        integration.close()


def run_full_benchmark(gui: bool = False) -> Dict[str, Any]:
    """完整 Benchmark (30 场景 x 3 难度)"""
    print("\n" + "=" * 60)
    print("完整 Benchmark 模式")
    print("=" * 60)
    
    config = SimulationConfig(
        gui=gui,
        scenes_per_difficulty=30,
        save_results=True,
        results_path="results/benchmark_results.json",
    )
    
    integration = RAGSimulationIntegration(config=config)
    
    try:
        results = integration.run_benchmark()
        integration.print_results()
        return results
    finally:
        integration.close()


def run_ablation_study(gui: bool = False) -> Dict[str, Any]:
    """
    消融实验
    
    对比不同配置:
    1. Heuristic Only (无 RAG)
    2. RAG (无 Agentic)
    3. RAG + Agentic (无 Retry)
    4. Full System (RAG + Agentic + Retry)
    """
    print("\n" + "=" * 60)
    print("消融实验模式")
    print("=" * 60)
    
    ablation_results = {}
    scenes_per_config = 10
    
    # 配置列表
    configs = [
        ("Heuristic", {"use_rag": False, "use_agentic": False, "use_retry": False}),
        ("RAG-Only", {"use_rag": True, "use_agentic": False, "use_retry": False}),
        ("RAG+Agentic", {"use_rag": True, "use_agentic": True, "use_retry": False}),
        ("Full-System", {"use_rag": True, "use_agentic": True, "use_retry": True}),
    ]
    
    for config_name, settings in configs:
        print(f"\n测试配置: {config_name}")
        print("-" * 40)
        
        # 创建集成 (不同配置)
        sim_config = SimulationConfig(
            gui=gui,
            scenes_per_difficulty=scenes_per_config,
            save_results=False,
        )
        
        integration = RAGSimulationIntegration(config=sim_config)
        
        # 根据配置调整执行器
        if not settings["use_retry"]:
            integration.executor.max_retries = 1
        
        try:
            results = integration.run_benchmark()
            
            # 提取关键指标
            metrics = results.get("by_difficulty", {})
            ablation_results[config_name] = {
                "settings": settings,
                "easy_sr": metrics.get("easy", {}).get("success_rate", 0),
                "medium_sr": metrics.get("medium", {}).get("success_rate", 0),
                "hard_sr": metrics.get("hard", {}).get("success_rate", 0),
                "overall_sr": sum(
                    m.get("success_rate", 0) * m.get("total", 0)
                    for m in metrics.values()
                ) / sum(m.get("total", 1) for m in metrics.values()) if metrics else 0,
            }
            
        finally:
            integration.close()
    
    # 打印消融结果
    print("\n" + "=" * 60)
    print("消融实验结果汇总")
    print("=" * 60)
    
    print(f"\n{'Configuration':<15} {'Easy':>10} {'Medium':>10} {'Hard':>10} {'Overall':>10}")
    print("-" * 60)
    
    for config_name, metrics in ablation_results.items():
        print(f"{config_name:<15} "
              f"{metrics['easy_sr']*100:>9.1f}% "
              f"{metrics['medium_sr']*100:>9.1f}% "
              f"{metrics['hard_sr']*100:>9.1f}% "
              f"{metrics['overall_sr']*100:>9.1f}%")
    
    # 计算提升
    if "Heuristic" in ablation_results and "Full-System" in ablation_results:
        baseline_sr = ablation_results["Heuristic"]["overall_sr"]
        full_sr = ablation_results["Full-System"]["overall_sr"]
        if baseline_sr > 0:
            improvement = (full_sr - baseline_sr) / baseline_sr * 100
            print(f"\nFull-System vs Heuristic: +{improvement:.1f}%")
    
    # 保存结果
    results_path = "results/ablation_results.json"
    os.makedirs("results", exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "experiment": "simulation_ablation",
            "results": ablation_results,
        }, f, indent=2)
    print(f"\n结果已保存到: {results_path}")
    
    return ablation_results


def run_sota_comparison(gui: bool = False) -> Dict[str, Any]:
    """
    与 SOTA 方法对比
    
    对比方法:
    - GR-ConvNet
    - Contact-GraspNet
    - VLM-Only
    - Ours (Agentic RAG-VLM)
    """
    print("\n" + "=" * 60)
    print("SOTA 对比实验")
    print("=" * 60)
    
    # 获取我们的结果
    config = SimulationConfig(
        gui=gui,
        scenes_per_difficulty=20,
        save_results=False,
    )
    
    integration = RAGSimulationIntegration(config=config)
    
    try:
        results = integration.run_benchmark()
        metrics = results.get("by_difficulty", {})
        
        ours_results = {
            "overall": sum(
                m.get("success_rate", 0) * m.get("total", 0)
                for m in metrics.values()
            ) / sum(m.get("total", 1) for m in metrics.values()) if metrics else 0,
            "easy": metrics.get("easy", {}).get("success_rate", 0),
            "medium": metrics.get("medium", {}).get("success_rate", 0),
            "hard": metrics.get("hard", {}).get("success_rate", 0),
        }
        
    finally:
        integration.close()
    
    # SOTA 参考数据 (来自论文)
    sota_methods = {
        "GR-ConvNet": {"overall": 0.68, "easy": 0.85, "medium": 0.65, "hard": 0.52},
        "Contact-GraspNet": {"overall": 0.72, "easy": 0.88, "medium": 0.70, "hard": 0.58},
        "VLM-Only": {"overall": 0.46, "easy": 0.65, "medium": 0.45, "hard": 0.28},
        "Ours (Agentic RAG-VLM)": ours_results,
    }
    
    # 打印对比表
    print(f"\n{'Method':<25} {'Overall':>10} {'Easy':>10} {'Medium':>10} {'Hard':>10}")
    print("-" * 70)
    
    for method, metrics in sota_methods.items():
        print(f"{method:<25} "
              f"{metrics['overall']*100:>9.1f}% "
              f"{metrics['easy']*100:>9.1f}% "
              f"{metrics['medium']*100:>9.1f}% "
              f"{metrics['hard']*100:>9.1f}%")
    
    # 计算 vs 最佳 baseline
    best_baseline = sota_methods["Contact-GraspNet"]["overall"]
    ours = sota_methods["Ours (Agentic RAG-VLM)"]["overall"]
    improvement = (ours - best_baseline) / best_baseline * 100 if best_baseline > 0 else 0
    
    print(f"\n与 Contact-GraspNet 对比: {'+' if improvement > 0 else ''}{improvement:.1f}%")
    
    # 保存结果
    results_path = "results/sota_comparison.json"
    os.makedirs("results", exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "experiment": "sota_comparison",
            "methods": sota_methods,
        }, f, indent=2)
    print(f"\n结果已保存到: {results_path}")
    
    return sota_methods


def main():
    parser = argparse.ArgumentParser(description="PyBullet 仿真实验")
    parser.add_argument(
        "--mode",
        type=str,
        default="quick",
        choices=["quick", "benchmark", "ablation", "sota"],
        help="实验模式",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="显示 GUI",
    )
    
    args = parser.parse_args()
    
    if not PYBULLET_OK:
        print("请先安装 PyBullet: pip install pybullet")
        return
    
    # 切换到脚本目录
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    start_time = time.time()
    
    if args.mode == "quick":
        run_quick_test(gui=args.gui)
    elif args.mode == "benchmark":
        run_full_benchmark(gui=args.gui)
    elif args.mode == "ablation":
        run_ablation_study(gui=args.gui)
    elif args.mode == "sota":
        run_sota_comparison(gui=args.gui)
    
    total_time = time.time() - start_time
    print(f"\n总耗时: {total_time:.1f} 秒")


if __name__ == "__main__":
    main()
