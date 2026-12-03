"""
统计显著性测试模块

为实验结果添加:
1. 标准差计算
2. 置信区间
3. t-test / ANOVA 显著性检验
4. 效应量 (Cohen's d)

参考:
- CCF论文标准要求统计显著性
- IROS/ICRA 论文需要 p-value 报告
"""

import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from scipy import stats
from datetime import datetime


@dataclass
class StatisticalResult:
    """统计结果"""
    mean: float
    std: float
    ci_lower: float  # 95% 置信区间下界
    ci_upper: float  # 95% 置信区间上界
    n_samples: int
    
    def __str__(self):
        return f"{self.mean:.1f}% ± {self.std:.1f}%"
    
    def to_latex(self):
        """LaTeX格式输出"""
        return f"${self.mean:.1f} \\pm {self.std:.1f}$"


@dataclass
class SignificanceTest:
    """显著性检验结果"""
    method1: str
    method2: str
    t_statistic: float
    p_value: float
    cohens_d: float  # 效应量
    is_significant: bool  # p < 0.05
    
    def significance_level(self) -> str:
        if self.p_value < 0.001:
            return "***"
        elif self.p_value < 0.01:
            return "**"
        elif self.p_value < 0.05:
            return "*"
        else:
            return "n.s."


class StatisticalAnalyzer:
    """统计分析器"""
    
    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
    
    def compute_stats(self, data: List[float]) -> StatisticalResult:
        """计算基本统计量"""
        n = len(data)
        mean = np.mean(data)
        std = np.std(data, ddof=1)  # 样本标准差
        
        # 95% 置信区间
        se = std / np.sqrt(n)
        t_critical = stats.t.ppf(1 - self.alpha/2, df=n-1)
        ci_lower = mean - t_critical * se
        ci_upper = mean + t_critical * se
        
        return StatisticalResult(
            mean=mean,
            std=std,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n_samples=n,
        )
    
    def independent_ttest(
        self, 
        data1: List[float], 
        data2: List[float],
        method1: str = "Method1",
        method2: str = "Method2",
    ) -> SignificanceTest:
        """独立样本t检验"""
        t_stat, p_value = stats.ttest_ind(data1, data2)
        
        # Cohen's d 效应量
        n1, n2 = len(data1), len(data2)
        var1, var2 = np.var(data1, ddof=1), np.var(data2, ddof=1)
        pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
        cohens_d = (np.mean(data1) - np.mean(data2)) / pooled_std if pooled_std > 0 else 0
        
        return SignificanceTest(
            method1=method1,
            method2=method2,
            t_statistic=t_stat,
            p_value=p_value,
            cohens_d=abs(cohens_d),
            is_significant=p_value < self.alpha,
        )
    
    def paired_ttest(
        self,
        data1: List[float],
        data2: List[float],
        method1: str = "Method1",
        method2: str = "Method2",
    ) -> SignificanceTest:
        """配对样本t检验 (同一场景下的对比)"""
        t_stat, p_value = stats.ttest_rel(data1, data2)
        
        # 配对Cohen's d
        diff = np.array(data1) - np.array(data2)
        cohens_d = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff) > 0 else 0
        
        return SignificanceTest(
            method1=method1,
            method2=method2,
            t_statistic=t_stat,
            p_value=p_value,
            cohens_d=abs(cohens_d),
            is_significant=p_value < self.alpha,
        )
    
    def anova(self, *groups: List[float]) -> Tuple[float, float]:
        """单因素ANOVA"""
        f_stat, p_value = stats.f_oneway(*groups)
        return f_stat, p_value


class RepeatedExperiment:
    """重复实验运行器"""
    
    def __init__(self, n_repeats: int = 5):
        self.n_repeats = n_repeats
        self.analyzer = StatisticalAnalyzer()
    
    def run_with_significance(
        self,
        experiment_fn,
        methods: List[str],
        **kwargs,
    ) -> Dict[str, Any]:
        """运行带统计显著性的实验"""
        from simulation.realistic_benchmark import RealisticBenchmark, BenchmarkConfig
        
        all_results = {method: [] for method in methods}
        
        print("=" * 60)
        print(f"运行 {self.n_repeats} 次重复实验 (统计显著性测试)")
        print("=" * 60)
        
        for repeat in range(self.n_repeats):
            seed = 42 + repeat * 100
            print(f"\n--- 第 {repeat+1}/{self.n_repeats} 次运行 (seed={seed}) ---")
            
            config = BenchmarkConfig(num_trials=30, random_seed=seed)
            benchmark = RealisticBenchmark(config)
            
            report = benchmark.run_benchmark(methods=methods)
            
            for method in methods:
                if method in report["methods"]:
                    overall = report["methods"][method]["overall"]["success_rate"]
                    all_results[method].append(overall)
        
        # 计算统计量
        stats_results = {}
        for method, values in all_results.items():
            stats_results[method] = self.analyzer.compute_stats(values)
        
        # 显著性检验
        significance_tests = []
        if "Ours-Full" in methods:
            ours_data = all_results["Ours-Full"]
            for method in methods:
                if method != "Ours-Full":
                    test = self.analyzer.independent_ttest(
                        ours_data, all_results[method],
                        "Ours-Full", method
                    )
                    significance_tests.append(test)
        
        return {
            "raw_results": all_results,
            "statistics": stats_results,
            "significance_tests": significance_tests,
            "n_repeats": self.n_repeats,
        }


def run_significance_experiment(n_repeats: int = 5):
    """运行带统计显著性的完整实验"""
    from simulation.realistic_benchmark import RealisticBenchmark, BenchmarkConfig
    
    methods = [
        "GR-ConvNet", "AnyGrasp", "Contact-GraspNet", 
        "CLIPort", "VLM-Only", "Ours-Full"
    ]
    
    all_results = {method: [] for method in methods}
    analyzer = StatisticalAnalyzer()
    
    print("=" * 70)
    print(f"统计显著性实验: {n_repeats} 次重复")
    print("=" * 70)
    
    for repeat in range(n_repeats):
        seed = 42 + repeat * 100
        print(f"\n[{repeat+1}/{n_repeats}] seed={seed}")
        
        config = BenchmarkConfig(num_trials=30, random_seed=seed)
        benchmark = RealisticBenchmark(config)
        report = benchmark.run_benchmark(methods=methods)
        
        for method in methods:
            if method in report["methods"]:
                overall = report["methods"][method]["overall"]["success_rate"]
                all_results[method].append(overall)
                print(f"  {method}: {overall:.1f}%")
    
    # 统计分析
    print("\n" + "=" * 70)
    print("统计结果 (mean ± std)")
    print("=" * 70)
    
    stats_results = {}
    for method, values in all_results.items():
        stat = analyzer.compute_stats(values)
        stats_results[method] = stat
        print(f"{method:<20} {stat.mean:>6.1f}% ± {stat.std:>5.1f}%  "
              f"[{stat.ci_lower:.1f}, {stat.ci_upper:.1f}]")
    
    # 显著性检验
    print("\n" + "=" * 70)
    print("显著性检验 (Ours-Full vs Baselines)")
    print("=" * 70)
    cohens_label = "Cohen's d"
    print(f"{'Comparison':<35} {'t-stat':>8} {'p-value':>10} {cohens_label:>10} {'Sig.':>6}")
    print("-" * 70)
    
    ours_data = all_results["Ours-Full"]
    significance_results = []
    
    for method in methods:
        if method != "Ours-Full":
            test = analyzer.independent_ttest(
                ours_data, all_results[method],
                "Ours-Full", method
            )
            significance_results.append(test)
            print(f"Ours-Full vs {method:<20} {test.t_statistic:>8.2f} "
                  f"{test.p_value:>10.4f} {test.cohens_d:>10.2f} "
                  f"{test.significance_level():>6}")
    
    # 保存结果
    output = {
        "timestamp": datetime.now().isoformat(),
        "n_repeats": n_repeats,
        "methods": {
            method: {
                "mean": float(stat.mean),
                "std": float(stat.std),
                "ci_lower": float(stat.ci_lower),
                "ci_upper": float(stat.ci_upper),
                "raw_values": [float(v) for v in all_results[method]],
            }
            for method, stat in stats_results.items()
        },
        "significance_tests": [
            {
                "comparison": f"{t.method1} vs {t.method2}",
                "t_statistic": float(t.t_statistic),
                "p_value": float(t.p_value),
                "cohens_d": float(t.cohens_d),
                "is_significant": bool(t.is_significant),
                "significance_level": t.significance_level(),
            }
            for t in significance_results
        ],
    }
    
    output_path = "results/statistical_significance.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存至: {output_path}")
    
    # 生成LaTeX表格
    print("\n" + "=" * 70)
    print("LaTeX 表格格式")
    print("=" * 70)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{SOTA Comparison with Statistical Significance}")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("Method & Overall (\\%) & p-value & Sig. \\\\")
    print("\\hline")
    
    for method in methods:
        stat = stats_results[method]
        if method == "Ours-Full":
            print(f"\\textbf{{{method}}} & $\\mathbf{{{stat.mean:.1f} \\pm {stat.std:.1f}}}$ & - & - \\\\")
        else:
            test = next(t for t in significance_results if t.method2 == method)
            print(f"{method} & ${stat.mean:.1f} \\pm {stat.std:.1f}$ & {test.p_value:.4f} & {test.significance_level()} \\\\")
    
    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")
    
    return output


def run_ablation_significance(n_repeats: int = 5):
    """消融实验统计显著性"""
    from simulation.realistic_benchmark import RealisticBenchmark, BenchmarkConfig
    
    methods = ["Ours-Full", "Ours-NoRecovery", "Ours-NoMemory", "Ours-NoRAG"]
    
    all_results = {method: [] for method in methods}
    analyzer = StatisticalAnalyzer()
    
    print("=" * 70)
    print(f"消融实验统计显著性: {n_repeats} 次重复")
    print("=" * 70)
    
    for repeat in range(n_repeats):
        seed = 42 + repeat * 100
        print(f"\n[{repeat+1}/{n_repeats}] seed={seed}")
        
        config = BenchmarkConfig(num_trials=30, random_seed=seed)
        benchmark = RealisticBenchmark(config)
        report = benchmark.run_benchmark(methods=methods)
        
        for method in methods:
            if method in report["methods"]:
                overall = report["methods"][method]["overall"]["success_rate"]
                all_results[method].append(overall)
    
    # 统计分析
    print("\n" + "=" * 70)
    print("消融实验统计结果")
    print("=" * 70)
    
    stats_results = {}
    for method, values in all_results.items():
        stat = analyzer.compute_stats(values)
        stats_results[method] = stat
        print(f"{method:<20} {stat.mean:>6.1f}% ± {stat.std:>5.1f}%")
    
    # 显著性检验
    print("\n显著性检验 (vs Full-System):")
    ours_data = all_results["Ours-Full"]
    
    for method in methods:
        if method != "Ours-Full":
            test = analyzer.paired_ttest(
                ours_data, all_results[method],
                "Ours-Full", method
            )
            component = method.replace("Ours-No", "")
            print(f"  {component} 的贡献: p={test.p_value:.4f} {test.significance_level()}, "
                  f"Cohen's d={test.cohens_d:.2f}")
    
    # 保存
    output = {
        "timestamp": datetime.now().isoformat(),
        "n_repeats": n_repeats,
        "ablation_results": {
            method: {
                "mean": float(stats_results[method].mean),
                "std": float(stats_results[method].std),
            }
            for method in methods
        }
    }
    
    output_path = "results/ablation_significance.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n结果已保存至: {output_path}")
    return output


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sota", "ablation", "all"], default="all")
    parser.add_argument("--repeats", type=int, default=5)
    
    args = parser.parse_args()
    
    if args.mode in ["sota", "all"]:
        run_significance_experiment(args.repeats)
    
    if args.mode in ["ablation", "all"]:
        run_ablation_significance(args.repeats)
