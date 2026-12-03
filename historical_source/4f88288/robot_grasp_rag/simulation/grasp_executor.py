"""
抓取执行器

功能:
1. 将 RAG 系统的抓取计划转换为仿真动作
2. 执行抓取序列
3. 处理抓取失败和重试
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum

from .pybullet_env import PyBulletGraspEnv, GraspPose, GraspResult


@dataclass
class GraspPlan:
    """RAG 系统生成的抓取计划"""
    target_object: str
    target_position: Tuple[float, float, float]
    grasp_type: str  # "top", "side", "pinch", "power"
    approach_direction: Tuple[float, float, float]
    gripper_width: float
    confidence: float
    affordance_info: Optional[Dict] = None
    constraints: Optional[List[str]] = None


class GraspStrategy(Enum):
    """抓取策略"""
    TOP_DOWN = "top_down"       # 顶部抓取
    SIDE = "side"              # 侧面抓取
    ANGLED = "angled"          # 倾斜抓取
    PINCH = "pinch"            # 捏取
    POWER = "power"            # 力抓取


class GraspExecutor:
    """
    抓取执行器
    
    将高层抓取计划转换为低层仿真动作
    """
    
    # 抓取类型到策略的映射
    GRASP_TYPE_MAPPING = {
        "top": GraspStrategy.TOP_DOWN,
        "side": GraspStrategy.SIDE,
        "angled": GraspStrategy.ANGLED,
        "pinch": GraspStrategy.PINCH,
        "power": GraspStrategy.POWER,
    }
    
    def __init__(self, env: PyBulletGraspEnv):
        """
        Args:
            env: PyBullet 环境
        """
        self.env = env
        
        # 执行参数
        self.approach_height = 0.15
        self.lift_height = 0.12
        self.max_retries = 3
        
        # 执行历史
        self.execution_history: List[Dict] = []
    
    def execute_plan(
        self,
        plan: GraspPlan,
        retry_on_failure: bool = True,
    ) -> Tuple[GraspResult, Dict[str, Any]]:
        """
        执行抓取计划
        
        Args:
            plan: 抓取计划
            retry_on_failure: 失败时是否重试
            
        Returns:
            (结果, 详细信息)
        """
        info = {
            "plan": {
                "target": plan.target_object,
                "grasp_type": plan.grasp_type,
                "confidence": plan.confidence,
            },
            "attempts": [],
        }
        
        # 转换为抓取姿态
        grasp_pose = self._plan_to_pose(plan)
        
        # 执行抓取
        result, exec_info = self.env.execute_grasp(
            grasp_pose,
            approach_height=self.approach_height,
            lift_height=self.lift_height,
        )
        
        info["attempts"].append({
            "attempt": 1,
            "result": result.value,
            "details": exec_info,
        })
        
        # 失败重试
        if result != GraspResult.SUCCESS and retry_on_failure:
            for attempt in range(2, self.max_retries + 1):
                # 调整策略
                adjusted_pose = self._adjust_grasp_pose(grasp_pose, result, attempt)
                
                result, exec_info = self.env.execute_grasp(
                    adjusted_pose,
                    approach_height=self.approach_height,
                    lift_height=self.lift_height,
                )
                
                info["attempts"].append({
                    "attempt": attempt,
                    "result": result.value,
                    "details": exec_info,
                })
                
                if result == GraspResult.SUCCESS:
                    break
        
        # 记录历史
        self.execution_history.append({
            "plan": plan,
            "result": result,
            "info": info,
        })
        
        return result, info
    
    def _plan_to_pose(self, plan: GraspPlan) -> GraspPose:
        """将抓取计划转换为抓取姿态"""
        strategy = self.GRASP_TYPE_MAPPING.get(plan.grasp_type, GraspStrategy.TOP_DOWN)
        
        # Panda 机器人末端执行器的方向
        # 默认夹爪朝下（顶部抓取）
        if strategy == GraspStrategy.TOP_DOWN:
            # 顶部抓取：夹爪朝下，手指沿 Y 轴
            # 使用更稳定的四元数
            orientation = (1.0, 0.0, 0.0, 0.0)  # 绕 X 轴旋转 180 度
            approach_direction = (0, 0, -1)
            
        elif strategy == GraspStrategy.SIDE:
            # 侧面抓取：夹爪水平
            orientation = (0.7071, 0.0, 0.0, 0.7071)  # 绕 X 轴旋转 90 度
            approach_direction = (-1, 0, 0)
            
        elif strategy == GraspStrategy.ANGLED:
            # 倾斜抓取：45度
            orientation = (0.9239, 0.0, 0.0, 0.3827)  # 绕 X 轴旋转 45 度
            approach_direction = (-0.7071, 0, -0.7071)
            
        else:
            # 默认顶部抓取
            orientation = (1.0, 0.0, 0.0, 0.0)
            approach_direction = (0, 0, -1)
        
        return GraspPose(
            position=plan.target_position,
            orientation=orientation,
            gripper_width=plan.gripper_width,
            approach_direction=approach_direction,
        )
    
    def _adjust_grasp_pose(
        self,
        original_pose: GraspPose,
        failure_result: GraspResult,
        attempt: int,
    ) -> GraspPose:
        """根据失败原因调整抓取姿态"""
        position = list(original_pose.position)
        gripper_width = original_pose.gripper_width
        
        if failure_result == GraspResult.MISS:
            # 抓空：调整位置
            offset = 0.01 * attempt
            position[2] -= offset  # 稍微降低
            
        elif failure_result == GraspResult.SLIP:
            # 滑落：增加夹紧
            gripper_width *= 0.9
            
        elif failure_result == GraspResult.DROP:
            # 掉落：更大夹紧力，调整高度
            gripper_width *= 0.8
            position[2] -= 0.005 * attempt
            
        elif failure_result == GraspResult.COLLISION:
            # 碰撞：调整接近方向
            position[2] += 0.02 * attempt  # 抬高
        
        return GraspPose(
            position=tuple(position),
            orientation=original_pose.orientation,
            gripper_width=gripper_width,
            approach_direction=original_pose.approach_direction,
        )
    
    def execute_sequence(
        self,
        plans: List[GraspPlan],
        stop_on_failure: bool = False,
    ) -> Tuple[List[GraspResult], Dict[str, Any]]:
        """
        执行抓取序列
        
        Args:
            plans: 抓取计划列表
            stop_on_failure: 失败时是否停止
            
        Returns:
            (结果列表, 汇总信息)
        """
        results = []
        total_info = {
            "total": len(plans),
            "success": 0,
            "failed": 0,
            "details": [],
        }
        
        for i, plan in enumerate(plans):
            result, info = self.execute_plan(plan)
            results.append(result)
            
            if result == GraspResult.SUCCESS:
                total_info["success"] += 1
            else:
                total_info["failed"] += 1
            
            total_info["details"].append({
                "index": i,
                "target": plan.target_object,
                "result": result.value,
            })
            
            if stop_on_failure and result != GraspResult.SUCCESS:
                break
        
        total_info["success_rate"] = total_info["success"] / len(plans) if plans else 0
        
        return results, total_info
    
    def create_grasp_plan(
        self,
        target_object: str,
        target_position: Tuple[float, float, float],
        grasp_type: str = "top",
        confidence: float = 0.8,
    ) -> GraspPlan:
        """便捷方法：创建抓取计划"""
        # 根据抓取类型确定参数
        if grasp_type == "pinch":
            gripper_width = 0.02
            approach = (0, 0, -1)
        elif grasp_type == "power":
            gripper_width = 0.06
            approach = (0, 0, -1)
        elif grasp_type == "side":
            gripper_width = 0.04
            approach = (-1, 0, 0)
        else:  # top
            gripper_width = 0.04
            approach = (0, 0, -1)
        
        return GraspPlan(
            target_object=target_object,
            target_position=target_position,
            grasp_type=grasp_type,
            approach_direction=approach,
            gripper_width=gripper_width,
            confidence=confidence,
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取执行统计"""
        if not self.execution_history:
            return {"total": 0}
        
        total = len(self.execution_history)
        success = sum(1 for h in self.execution_history if h["result"] == GraspResult.SUCCESS)
        
        # 按失败类型统计
        failure_counts = {}
        for h in self.execution_history:
            if h["result"] != GraspResult.SUCCESS:
                failure_type = h["result"].value
                failure_counts[failure_type] = failure_counts.get(failure_type, 0) + 1
        
        return {
            "total": total,
            "success": success,
            "failed": total - success,
            "success_rate": success / total,
            "failure_breakdown": failure_counts,
        }
    
    def clear_history(self):
        """清空执行历史"""
        self.execution_history = []
