"""
RAG 系统与仿真环境集成

功能:
1. 连接 Unified Agentic RAG 与 PyBullet 仿真
2. 完整的视觉-检索-规划-执行循环
3. 端到端性能评估
"""

import time
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from PIL import Image

# 仿真模块
from .pybullet_env import PyBulletGraspEnv, GraspPose, GraspResult
from .grasp_executor import GraspExecutor, GraspPlan
from .scene_generator import SceneGenerator, SceneDifficulty, SceneType, SceneConfig
from .evaluator import GraspEvaluator, BASELINE_METRICS

# 尝试导入核心模块
try:
    import sys
    sys.path.insert(0, "..")
    from core.unified_agentic_rag import UnifiedAgenticRAG, GraspRequest
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("[Warning] UnifiedAgenticRAG not available")


@dataclass
class SimulationConfig:
    """仿真配置"""
    gui: bool = True
    num_scenes: int = 10
    scenes_per_difficulty: int = 10
    max_grasps_per_scene: int = 5
    save_results: bool = True
    results_path: str = "results/simulation_results.json"


class RAGSimulationIntegration:
    """
    RAG 系统与仿真环境的集成
    
    实现完整的视觉-检索-规划-执行闭环
    """
    
    def __init__(
        self,
        rag_system: Optional[Any] = None,
        config: Optional[SimulationConfig] = None,
    ):
        """
        Args:
            rag_system: RAG 系统实例 (可选)
            config: 仿真配置
        """
        self.config = config or SimulationConfig()
        
        # 初始化仿真组件
        self.env = PyBulletGraspEnv(gui=self.config.gui)
        self.scene_generator = SceneGenerator(self.env)
        self.executor = GraspExecutor(self.env)
        self.evaluator = GraspEvaluator()
        
        # RAG 系统
        self.rag_system = rag_system
        
        # 运行统计
        self.run_stats: Dict[str, Any] = {}
    
    def run_single_scene(
        self,
        difficulty: SceneDifficulty = SceneDifficulty.MEDIUM,
        scene_type: SceneType = SceneType.RANDOM,
        target_object: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        运行单个场景测试
        
        Args:
            difficulty: 场景难度
            scene_type: 场景类型
            target_object: 目标物体 (可选)
            
        Returns:
            场景结果
        """
        scene_start_time = time.time()
        
        # 1. 生成场景
        if difficulty == SceneDifficulty.EASY:
            scene_info = self.scene_generator.generate_easy_scene()
        elif difficulty == SceneDifficulty.MEDIUM:
            scene_info = self.scene_generator.generate_medium_scene()
        elif difficulty == SceneDifficulty.HARD:
            scene_info = self.scene_generator.generate_hard_scene()
        else:
            scene_info = self.scene_generator.generate_extreme_scene()
        
        # 2. 获取视觉观察
        rgb_image, depth_image = self.env.get_camera_image()
        
        # 3. 选择目标物体
        if target_object is None:
            # 默认选择第一个物体
            target = scene_info["objects"][0] if scene_info["objects"] else None
        else:
            target = next(
                (obj for obj in scene_info["objects"] if target_object in obj["name"]),
                None
            )
        
        if target is None:
            return {"error": "No target object found", "scene": scene_info}
        
        # 4. 调用 RAG 系统生成抓取计划
        planning_start = time.time()
        
        if self.rag_system and RAG_AVAILABLE:
            # 使用完整 RAG 系统
            grasp_plan = self._query_rag_system(
                rgb_image,
                depth_image,
                target["name"],
                scene_info,
            )
        else:
            # 使用简单启发式方法
            grasp_plan = self._heuristic_grasp_plan(target)
        
        planning_time = time.time() - planning_start
        
        # 5. 执行抓取
        execution_start = time.time()
        result, exec_info = self.executor.execute_plan(grasp_plan)
        execution_time = time.time() - execution_start
        
        # 6. 记录结果
        self.evaluator.record_grasp(
            result=result,
            target_object=target["name"],
            grasp_type=grasp_plan.grasp_type,
            attempts=len(exec_info.get("attempts", [1])),
            execution_time=execution_time,
            planning_time=planning_time,
            confidence=grasp_plan.confidence,
            is_fragile=target.get("is_fragile", False),
            scene_id=f"scene_{len(self.evaluator.scene_records)}",
        )
        
        total_time = time.time() - scene_start_time
        
        return {
            "success": result == GraspResult.SUCCESS,
            "result": result.value,
            "target": target["name"],
            "grasp_type": grasp_plan.grasp_type,
            "planning_time": planning_time,
            "execution_time": execution_time,
            "total_time": total_time,
            "attempts": len(exec_info.get("attempts", [1])),
            "scene_info": scene_info,
        }
    
    def run_benchmark(
        self,
        scenes_per_difficulty: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        运行完整 benchmark
        
        Returns:
            Benchmark 结果
        """
        scenes_per_difficulty = scenes_per_difficulty or self.config.scenes_per_difficulty
        
        results = {
            "easy": [],
            "medium": [],
            "hard": [],
        }
        
        # 设置 baseline
        self.evaluator.set_baseline()
        
        benchmark_start = time.time()
        
        for difficulty_name, difficulty in [
            ("easy", SceneDifficulty.EASY),
            ("medium", SceneDifficulty.MEDIUM),
            ("hard", SceneDifficulty.HARD),
        ]:
            print(f"\n运行 {difficulty_name} 场景 ({scenes_per_difficulty} 个)...")
            
            for i in range(scenes_per_difficulty):
                try:
                    result = self.run_single_scene(difficulty=difficulty)
                    results[difficulty_name].append(result)
                    
                    status = "✓" if result.get("success") else "✗"
                    print(f"  [{i+1}/{scenes_per_difficulty}] {status} {result.get('target', 'unknown')}")
                    
                except Exception as e:
                    print(f"  [{i+1}/{scenes_per_difficulty}] Error: {e}")
                    results[difficulty_name].append({"error": str(e)})
        
        benchmark_time = time.time() - benchmark_start
        
        # 计算统计
        summary = {
            "total_scenes": sum(len(r) for r in results.values()),
            "total_time": benchmark_time,
            "by_difficulty": {},
        }
        
        for difficulty_name in results:
            valid = [r for r in results[difficulty_name] if "success" in r]
            if valid:
                success_count = sum(1 for r in valid if r["success"])
                summary["by_difficulty"][difficulty_name] = {
                    "total": len(valid),
                    "success": success_count,
                    "success_rate": success_count / len(valid),
                }
        
        # 生成评估报告
        if self.config.save_results:
            report = self.evaluator.generate_report(self.config.results_path)
            summary["report"] = report
        
        # 与 baseline 对比
        comparison = self.evaluator.compare_with_baseline()
        summary["baseline_comparison"] = comparison
        
        self.run_stats = summary
        
        return summary
    
    def _query_rag_system(
        self,
        rgb_image: np.ndarray,
        depth_image: np.ndarray,
        target_name: str,
        scene_info: Dict,
    ) -> GraspPlan:
        """调用 RAG 系统生成抓取计划"""
        # 转换图像格式
        pil_image = Image.fromarray(rgb_image)
        
        # 构造请求
        request = GraspRequest(
            image=pil_image,
            task_description=f"Grasp the {target_name}",
            target_object=target_name,
            scene_context=scene_info,
        )
        
        # 调用 RAG 系统
        response = self.rag_system.process_request(request)
        
        # 解析结果
        if response.success:
            return GraspPlan(
                target_object=target_name,
                target_position=response.grasp_pose[:3],
                grasp_type=response.grasp_type,
                approach_direction=response.approach_direction,
                gripper_width=response.gripper_width,
                confidence=response.confidence,
                affordance_info=response.affordance_info,
                constraints=response.constraints,
            )
        else:
            # 回退到启发式方法
            return self._heuristic_grasp_plan({"name": target_name, "position": scene_info["objects"][0]["position"]})
    
    def _heuristic_grasp_plan(self, target: Dict) -> GraspPlan:
        """启发式抓取计划 (无 RAG 时使用)"""
        # 获取物体位置
        if "id" in target:
            position = self.env.get_object_position(target["id"])
        else:
            position = target.get("position", (0.5, 0, 0.7))
        
        # 根据类别选择抓取类型
        category = target.get("category", "box")
        
        if category in ["cup", "bottle", "cylinder"]:
            grasp_type = "side"
            gripper_width = 0.05
        elif category in ["bowl", "sphere", "ball"]:
            grasp_type = "top"
            gripper_width = 0.06
        else:
            grasp_type = "top"
            gripper_width = 0.04
        
        return GraspPlan(
            target_object=target.get("name", "object"),
            target_position=position,
            grasp_type=grasp_type,
            approach_direction=(0, 0, -1),
            gripper_width=gripper_width,
            confidence=0.7,
        )
    
    def print_results(self):
        """打印结果"""
        self.evaluator.print_summary()
        
        if "baseline_comparison" in self.run_stats:
            comp = self.run_stats["baseline_comparison"]
            print("\n与 Baseline 对比:")
            print("-" * 40)
            
            if "improvements" in comp:
                for metric, improvement in comp["improvements"].items():
                    sign = "+" if improvement > 0 else ""
                    print(f"  {metric}: {sign}{improvement:.1f}%")
    
    def close(self):
        """关闭环境"""
        self.env.close()


def run_quick_test():
    """快速测试函数"""
    print("=" * 60)
    print("PyBullet 抓取仿真快速测试")
    print("=" * 60)
    
    config = SimulationConfig(
        gui=False,  # 无头模式
        scenes_per_difficulty=3,
    )
    
    integration = RAGSimulationIntegration(config=config)
    
    try:
        # 运行 benchmark
        results = integration.run_benchmark()
        
        # 打印结果
        integration.print_results()
        
        return results
        
    finally:
        integration.close()


if __name__ == "__main__":
    run_quick_test()
