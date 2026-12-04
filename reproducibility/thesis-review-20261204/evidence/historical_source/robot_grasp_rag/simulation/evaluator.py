"""
抓取评估器

功能:
1. 评估单次抓取
2. 评估抓取序列
3. 生成综合报告
4. 与 baseline 对比
"""

import json
import time
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from .pybullet_env import GraspResult


@dataclass
class GraspMetrics:
    """抓取评估指标"""
    success_rate: float = 0.0
    miss_rate: float = 0.0
    slip_rate: float = 0.0
    collision_rate: float = 0.0
    drop_rate: float = 0.0
    avg_attempts: float = 0.0
    avg_execution_time: float = 0.0
    total_grasps: int = 0


@dataclass
class SceneMetrics:
    """场景评估指标"""
    difficulty: str = ""
    num_objects: int = 0
    grasped_objects: int = 0
    completion_rate: float = 0.0
    collision_free_rate: float = 0.0
    grasp_metrics: GraspMetrics = field(default_factory=GraspMetrics)


@dataclass
class SystemMetrics:
    """系统评估指标"""
    # 抓取成功率
    overall_success_rate: float = 0.0
    easy_success_rate: float = 0.0
    medium_success_rate: float = 0.0
    hard_success_rate: float = 0.0
    
    # 效率指标
    avg_planning_time: float = 0.0
    avg_execution_time: float = 0.0
    avg_total_time: float = 0.0
    
    # 鲁棒性指标
    retry_success_rate: float = 0.0  # 重试后成功率
    first_attempt_success_rate: float = 0.0  # 首次成功率
    
    # 安全指标
    collision_rate: float = 0.0
    fragile_damage_rate: float = 0.0


class GraspEvaluator:
    """
    抓取评估器
    
    综合评估抓取系统性能
    """
    
    def __init__(self):
        # 评估记录
        self.grasp_records: List[Dict] = []
        self.scene_records: List[Dict] = []
        
        # Baseline 对比数据
        self.baseline_metrics: Optional[SystemMetrics] = None
    
    def record_grasp(
        self,
        result: GraspResult,
        target_object: str,
        grasp_type: str,
        attempts: int,
        execution_time: float,
        planning_time: float = 0.0,
        confidence: float = 0.0,
        is_fragile: bool = False,
        scene_id: Optional[str] = None,
    ):
        """记录一次抓取"""
        self.grasp_records.append({
            "timestamp": datetime.now().isoformat(),
            "result": result.value,
            "target_object": target_object,
            "grasp_type": grasp_type,
            "attempts": attempts,
            "execution_time": execution_time,
            "planning_time": planning_time,
            "confidence": confidence,
            "is_fragile": is_fragile,
            "scene_id": scene_id,
        })
    
    def record_scene(
        self,
        scene_id: str,
        difficulty: str,
        num_objects: int,
        grasped_objects: int,
        grasp_results: List[GraspResult],
        total_time: float,
        collisions: int = 0,
        fragile_damaged: int = 0,
    ):
        """记录场景结果"""
        self.scene_records.append({
            "scene_id": scene_id,
            "difficulty": difficulty,
            "num_objects": num_objects,
            "grasped_objects": grasped_objects,
            "completion_rate": grasped_objects / num_objects if num_objects > 0 else 0,
            "results": [r.value for r in grasp_results],
            "success_count": sum(1 for r in grasp_results if r == GraspResult.SUCCESS),
            "total_time": total_time,
            "collisions": collisions,
            "fragile_damaged": fragile_damaged,
            "timestamp": datetime.now().isoformat(),
        })
    
    def compute_grasp_metrics(
        self,
        records: Optional[List[Dict]] = None,
    ) -> GraspMetrics:
        """计算抓取指标"""
        records = records or self.grasp_records
        
        if not records:
            return GraspMetrics()
        
        total = len(records)
        
        # 统计结果分布
        result_counts = {}
        for r in records:
            result = r["result"]
            result_counts[result] = result_counts.get(result, 0) + 1
        
        return GraspMetrics(
            success_rate=result_counts.get("success", 0) / total,
            miss_rate=result_counts.get("miss", 0) / total,
            slip_rate=result_counts.get("slip", 0) / total,
            collision_rate=result_counts.get("collision", 0) / total,
            drop_rate=result_counts.get("drop", 0) / total,
            avg_attempts=sum(r["attempts"] for r in records) / total,
            avg_execution_time=sum(r["execution_time"] for r in records) / total,
            total_grasps=total,
        )
    
    def compute_system_metrics(self) -> SystemMetrics:
        """计算系统指标"""
        metrics = SystemMetrics()
        
        if not self.grasp_records:
            return metrics
        
        # 整体成功率
        total = len(self.grasp_records)
        success = sum(1 for r in self.grasp_records if r["result"] == "success")
        metrics.overall_success_rate = success / total
        
        # 按难度分类
        if self.scene_records:
            for difficulty in ["easy", "medium", "hard"]:
                scenes = [s for s in self.scene_records if s["difficulty"] == difficulty]
                if scenes:
                    total_grasps = sum(s["success_count"] + len(s["results"]) - s["success_count"] for s in scenes)
                    total_success = sum(s["success_count"] for s in scenes)
                    rate = total_success / total_grasps if total_grasps > 0 else 0
                    
                    if difficulty == "easy":
                        metrics.easy_success_rate = rate
                    elif difficulty == "medium":
                        metrics.medium_success_rate = rate
                    else:
                        metrics.hard_success_rate = rate
        
        # 效率指标
        metrics.avg_planning_time = sum(r["planning_time"] for r in self.grasp_records) / total
        metrics.avg_execution_time = sum(r["execution_time"] for r in self.grasp_records) / total
        metrics.avg_total_time = metrics.avg_planning_time + metrics.avg_execution_time
        
        # 鲁棒性指标
        first_attempt_success = sum(1 for r in self.grasp_records 
                                    if r["result"] == "success" and r["attempts"] == 1)
        metrics.first_attempt_success_rate = first_attempt_success / total
        
        retry_records = [r for r in self.grasp_records if r["attempts"] > 1]
        if retry_records:
            retry_success = sum(1 for r in retry_records if r["result"] == "success")
            metrics.retry_success_rate = retry_success / len(retry_records)
        
        # 安全指标
        metrics.collision_rate = sum(1 for r in self.grasp_records 
                                     if r["result"] == "collision") / total
        
        fragile_records = [r for r in self.grasp_records if r.get("is_fragile", False)]
        if fragile_records:
            fragile_damaged = sum(1 for r in fragile_records if r["result"] != "success")
            metrics.fragile_damage_rate = fragile_damaged / len(fragile_records)
        
        return metrics
    
    def compare_with_baseline(
        self,
        baseline: Optional[SystemMetrics] = None,
    ) -> Dict[str, Any]:
        """与 baseline 对比"""
        baseline = baseline or self.baseline_metrics
        if baseline is None:
            return {"error": "No baseline provided"}
        
        current = self.compute_system_metrics()
        
        def improvement(current_val, baseline_val):
            if baseline_val == 0:
                return float("inf") if current_val > 0 else 0
            return (current_val - baseline_val) / baseline_val * 100
        
        return {
            "current": {
                "overall_success_rate": current.overall_success_rate,
                "easy_success_rate": current.easy_success_rate,
                "medium_success_rate": current.medium_success_rate,
                "hard_success_rate": current.hard_success_rate,
                "first_attempt_success_rate": current.first_attempt_success_rate,
            },
            "baseline": {
                "overall_success_rate": baseline.overall_success_rate,
                "easy_success_rate": baseline.easy_success_rate,
                "medium_success_rate": baseline.medium_success_rate,
                "hard_success_rate": baseline.hard_success_rate,
                "first_attempt_success_rate": baseline.first_attempt_success_rate,
            },
            "improvements": {
                "overall": improvement(current.overall_success_rate, baseline.overall_success_rate),
                "easy": improvement(current.easy_success_rate, baseline.easy_success_rate),
                "medium": improvement(current.medium_success_rate, baseline.medium_success_rate),
                "hard": improvement(current.hard_success_rate, baseline.hard_success_rate),
                "first_attempt": improvement(current.first_attempt_success_rate, baseline.first_attempt_success_rate),
            },
        }
    
    def generate_report(self, save_path: Optional[str] = None) -> Dict[str, Any]:
        """生成评估报告"""
        grasp_metrics = self.compute_grasp_metrics()
        system_metrics = self.compute_system_metrics()
        
        report = {
            "summary": {
                "total_grasps": grasp_metrics.total_grasps,
                "total_scenes": len(self.scene_records),
                "overall_success_rate": system_metrics.overall_success_rate,
                "generated_at": datetime.now().isoformat(),
            },
            "grasp_metrics": {
                "success_rate": grasp_metrics.success_rate,
                "miss_rate": grasp_metrics.miss_rate,
                "slip_rate": grasp_metrics.slip_rate,
                "collision_rate": grasp_metrics.collision_rate,
                "drop_rate": grasp_metrics.drop_rate,
                "avg_attempts": grasp_metrics.avg_attempts,
                "avg_execution_time": grasp_metrics.avg_execution_time,
            },
            "system_metrics": {
                "by_difficulty": {
                    "easy": system_metrics.easy_success_rate,
                    "medium": system_metrics.medium_success_rate,
                    "hard": system_metrics.hard_success_rate,
                },
                "efficiency": {
                    "avg_planning_time": system_metrics.avg_planning_time,
                    "avg_execution_time": system_metrics.avg_execution_time,
                    "avg_total_time": system_metrics.avg_total_time,
                },
                "robustness": {
                    "first_attempt_success_rate": system_metrics.first_attempt_success_rate,
                    "retry_success_rate": system_metrics.retry_success_rate,
                },
                "safety": {
                    "collision_rate": system_metrics.collision_rate,
                    "fragile_damage_rate": system_metrics.fragile_damage_rate,
                },
            },
        }
        
        # 如果有 baseline，添加对比
        if self.baseline_metrics:
            report["baseline_comparison"] = self.compare_with_baseline()
        
        # 保存报告
        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report
    
    def set_baseline(
        self,
        success_rate: float = 0.46,
        easy_rate: float = 0.65,
        medium_rate: float = 0.45,
        hard_rate: float = 0.28,
    ):
        """设置 baseline 指标（用于对比）"""
        self.baseline_metrics = SystemMetrics(
            overall_success_rate=success_rate,
            easy_success_rate=easy_rate,
            medium_success_rate=medium_rate,
            hard_success_rate=hard_rate,
            first_attempt_success_rate=success_rate * 0.7,  # 估计值
        )
    
    def reset(self):
        """重置评估器"""
        self.grasp_records = []
        self.scene_records = []
    
    def print_summary(self):
        """打印评估摘要"""
        metrics = self.compute_system_metrics()
        
        print("\n" + "=" * 60)
        print("抓取系统评估报告")
        print("=" * 60)
        
        print(f"\n总抓取次数: {len(self.grasp_records)}")
        print(f"总场景数: {len(self.scene_records)}")
        
        print(f"\n整体成功率: {metrics.overall_success_rate:.1%}")
        print(f"  - Easy:   {metrics.easy_success_rate:.1%}")
        print(f"  - Medium: {metrics.medium_success_rate:.1%}")
        print(f"  - Hard:   {metrics.hard_success_rate:.1%}")
        
        print(f"\n首次成功率: {metrics.first_attempt_success_rate:.1%}")
        print(f"重试成功率: {metrics.retry_success_rate:.1%}")
        
        print(f"\n碰撞率: {metrics.collision_rate:.1%}")
        print(f"易碎品损坏率: {metrics.fragile_damage_rate:.1%}")
        
        print(f"\n平均执行时间: {metrics.avg_execution_time:.2f}s")
        print("=" * 60)


# Baseline 参考数据
BASELINE_METRICS = {
    "GR-ConvNet": SystemMetrics(
        overall_success_rate=0.68,
        easy_success_rate=0.85,
        medium_success_rate=0.65,
        hard_success_rate=0.52,
    ),
    "Contact-GraspNet": SystemMetrics(
        overall_success_rate=0.72,
        easy_success_rate=0.88,
        medium_success_rate=0.70,
        hard_success_rate=0.58,
    ),
    "VLM-Only": SystemMetrics(
        overall_success_rate=0.46,
        easy_success_rate=0.65,
        medium_success_rate=0.45,
        hard_success_rate=0.28,
    ),
}
