"""
PyBullet 抓取仿真环境

功能:
1. 场景初始化 (桌面 + 物体)
2. 机械臂控制 (Franka Panda)
3. 抓取执行与评估
4. 视觉渲染 (RGB + Depth)
"""

import os
import time
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum

try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False
    print("[Warning] PyBullet not installed. Run: pip install pybullet")


class GraspResult(Enum):
    """抓取结果"""
    SUCCESS = "success"
    SLIP = "slip"
    COLLISION = "collision"
    MISS = "miss"
    DROP = "drop"
    UNREACHABLE = "unreachable"


@dataclass
class GraspPose:
    """抓取姿态"""
    position: Tuple[float, float, float]  # (x, y, z)
    orientation: Tuple[float, float, float, float]  # quaternion (x, y, z, w)
    gripper_width: float = 0.04
    approach_direction: Tuple[float, float, float] = (0, 0, -1)


@dataclass
class ObjectInfo:
    """物体信息"""
    id: int
    name: str
    category: str
    position: Tuple[float, float, float]
    orientation: Tuple[float, float, float, float]
    scale: float = 1.0
    mass: float = 0.1
    is_fragile: bool = False


class PyBulletGraspEnv:
    """
    PyBullet 抓取仿真环境
    
    使用 Franka Panda 机械臂进行抓取仿真
    """
    
    # 常用物体 URDF 路径映射
    OBJECT_URDFS = {
        "cup": "urdf/objects/cup.urdf",
        "bottle": "urdf/objects/bottle.urdf",
        "bowl": "urdf/objects/bowl.urdf",
        "box": "urdf/objects/box.urdf",
        "sphere": "urdf/objects/sphere.urdf",
        "cylinder": "urdf/objects/cylinder.urdf",
    }
    
    def __init__(
        self,
        gui: bool = True,
        time_step: float = 1/240,
        gravity: float = -9.81,
        camera_config: Optional[Dict] = None,
    ):
        """
        初始化仿真环境
        
        Args:
            gui: 是否显示 GUI
            time_step: 仿真时间步长
            gravity: 重力加速度
            camera_config: 相机配置
        """
        if not PYBULLET_AVAILABLE:
            raise ImportError("PyBullet not installed. Run: pip install pybullet")
        
        self.gui = gui
        self.time_step = time_step
        self.gravity = gravity
        
        # 相机配置
        self.camera_config = camera_config or {
            "width": 640,
            "height": 480,
            "fov": 60,
            "near": 0.01,
            "far": 10.0,
            "position": [0.5, 0, 0.8],
            "target": [0.5, 0, 0.2],
            "up": [0, 0, 1],
        }
        
        # 环境状态
        self.physics_client = None
        self.robot_id = None
        self.table_id = None
        self.objects: Dict[int, ObjectInfo] = {}
        
        # 机械臂关节配置 (Franka Panda)
        self.arm_joints = [0, 1, 2, 3, 4, 5, 6]  # 7 DOF
        self.gripper_joints = [9, 10]  # 两个手指
        self.end_effector_link = 11
        
        # 初始关节位置
        self.home_position = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
        
        self._initialized = False
    
    def reset(self) -> Dict[str, Any]:
        """重置环境"""
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
        
        # 创建仿真
        if self.gui:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, self.gravity)
        p.setTimeStep(self.time_step)
        
        # 加载地面
        p.loadURDF("plane.urdf")
        
        # 加载桌子
        self.table_id = p.loadURDF(
            "table/table.urdf",
            basePosition=[0.5, 0, 0],
            baseOrientation=[0, 0, 0, 1],
        )
        
        # 加载机械臂
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
            useFixedBase=True,
        )
        
        # 设置初始姿态
        for i, joint_idx in enumerate(self.arm_joints):
            p.resetJointState(self.robot_id, joint_idx, self.home_position[i])
        
        # 打开夹爪
        self._set_gripper(0.04)
        
        # 清空物体列表
        self.objects = {}
        
        self._initialized = True
        
        return self._get_observation()
    
    def add_object(
        self,
        name: str,
        category: str,
        position: Tuple[float, float, float],
        orientation: Tuple[float, float, float, float] = (0, 0, 0, 1),
        scale: float = 1.0,
        mass: float = 0.1,
        color: Tuple[float, float, float, float] = None,
        is_fragile: bool = False,
    ) -> int:
        """
        添加物体到场景
        
        Returns:
            物体 ID
        """
        # 使用基础形状创建物体
        if category in ["cup", "bottle", "cylinder"]:
            # 圆柱体
            collision_shape = p.createCollisionShape(
                p.GEOM_CYLINDER,
                radius=0.03 * scale,
                height=0.08 * scale,
            )
            visual_shape = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=0.03 * scale,
                length=0.08 * scale,
                rgbaColor=color or [0.8, 0.2, 0.2, 1],
            )
        elif category in ["bowl", "sphere", "fruit"]:
            # 球体
            collision_shape = p.createCollisionShape(
                p.GEOM_SPHERE,
                radius=0.04 * scale,
            )
            visual_shape = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=0.04 * scale,
                rgbaColor=color or [0.2, 0.8, 0.2, 1],
            )
        else:
            # 盒子
            collision_shape = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[0.03 * scale, 0.03 * scale, 0.04 * scale],
            )
            visual_shape = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[0.03 * scale, 0.03 * scale, 0.04 * scale],
                rgbaColor=color or [0.2, 0.2, 0.8, 1],
            )
        
        obj_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=position,
            baseOrientation=orientation,
        )
        
        # 记录物体信息
        self.objects[obj_id] = ObjectInfo(
            id=obj_id,
            name=name,
            category=category,
            position=position,
            orientation=orientation,
            scale=scale,
            mass=mass,
            is_fragile=is_fragile,
        )
        
        return obj_id
    
    def get_camera_image(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取相机图像
        
        Returns:
            (rgb_image, depth_image)
        """
        cfg = self.camera_config
        
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=cfg["position"],
            cameraTargetPosition=cfg["target"],
            cameraUpVector=cfg["up"],
        )
        
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=cfg["fov"],
            aspect=cfg["width"] / cfg["height"],
            nearVal=cfg["near"],
            farVal=cfg["far"],
        )
        
        _, _, rgb, depth, _ = p.getCameraImage(
            width=cfg["width"],
            height=cfg["height"],
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
        )
        
        rgb = np.array(rgb, dtype=np.uint8).reshape(cfg["height"], cfg["width"], 4)[:, :, :3]
        depth = np.array(depth, dtype=np.float32).reshape(cfg["height"], cfg["width"])
        
        return rgb, depth
    
    def execute_grasp(
        self,
        grasp_pose: GraspPose,
        approach_height: float = 0.15,
        lift_height: float = 0.1,
        grasp_force: float = 50.0,
    ) -> Tuple[GraspResult, Dict[str, Any]]:
        """
        执行抓取动作（静态模式 - 不使用物理仿真）
        
        注：这是一个简化版本，主要用于快速验证 RAG 系统的抓取规划
        """
        info = {"stages": []}
        
        try:
            # 获取目标物体位置
            target_obj_id = None
            target_obj_pos = None
            min_dist = float('inf')
            
            for obj_id, obj_info in self.objects.items():
                obj_pos, _ = p.getBasePositionAndOrientation(obj_id)
                dist = np.linalg.norm(np.array(obj_pos[:2]) - np.array(grasp_pose.position[:2]))
                if dist < min_dist:
                    min_dist = dist
                    target_obj_id = obj_id
                    target_obj_pos = obj_pos
            
            if target_obj_id is None or min_dist > 0.1:
                info["stages"].append(("approach", False))
                return GraspResult.MISS, info
            
            # 1. 检查 approach 位置是否可达
            approach_pos = (
                grasp_pose.position[0],
                grasp_pose.position[1],
                grasp_pose.position[2] + approach_height,
            )
            success = self._check_reachable(approach_pos)
            info["stages"].append(("approach", success))
            if not success:
                return GraspResult.UNREACHABLE, info
            
            # 2. 检查抓取位置是否可达
            success = self._check_reachable(grasp_pose.position)
            info["stages"].append(("descend", success))
            if not success:
                return GraspResult.UNREACHABLE, info
            
            # 3. 检查夹爪宽度是否合适
            obj_info = self.objects[target_obj_id]
            obj_size = 0.06 * obj_info.scale  # 估计物体宽度
            
            if grasp_pose.gripper_width < obj_size * 0.5:
                # 夹爪太窄
                info["stages"].append(("grasp", False))
                return GraspResult.MISS, info
            
            info["grasped_object"] = target_obj_id
            
            # 4. 检查抬起位置
            lift_pos = (
                grasp_pose.position[0],
                grasp_pose.position[1],
                grasp_pose.position[2] + lift_height,
            )
            success = self._check_reachable(lift_pos)
            info["stages"].append(("lift", success))
            
            # 5. 模拟抓取成功 - 更新物体位置
            new_obj_pos = (
                lift_pos[0],
                lift_pos[1],
                lift_pos[2] - 0.05,  # 物体在夹爪下方
            )
            p.resetBasePositionAndOrientation(
                target_obj_id,
                new_obj_pos,
                (0, 0, 0, 1)
            )
            
            # 根据条件判断成功率
            success_prob = 0.8  # 基础成功率
            
            # 根据物体类型调整
            if obj_info.is_fragile:
                success_prob -= 0.1
            
            # 根据位置精度调整
            pos_error = np.linalg.norm(np.array(target_obj_pos[:2]) - np.array(grasp_pose.position[:2]))
            if pos_error > 0.02:
                success_prob -= 0.2
            
            # 随机决定成功
            import random
            if random.random() < success_prob:
                return GraspResult.SUCCESS, info
            else:
                # 模拟掉落
                drop_pos = (
                    target_obj_pos[0] + random.uniform(-0.1, 0.1),
                    target_obj_pos[1] + random.uniform(-0.1, 0.1),
                    0.625 + 0.05,  # 回到桌面
                )
                p.resetBasePositionAndOrientation(target_obj_id, drop_pos, (0, 0, 0, 1))
                return GraspResult.DROP, info
            
        except Exception as e:
            info["error"] = str(e)
            return GraspResult.COLLISION, info
    
    def _check_reachable(self, position: Tuple[float, float, float]) -> bool:
        """检查位置是否可达"""
        joint_positions = p.calculateInverseKinematics(
            self.robot_id,
            self.end_effector_link,
            position,
            maxNumIterations=100,
        )
        
        # 临时设置关节并检查
        for i, joint_idx in enumerate(self.arm_joints):
            if i < len(joint_positions):
                p.resetJointState(self.robot_id, joint_idx, joint_positions[i])
        
        ee_state = p.getLinkState(self.robot_id, self.end_effector_link)
        current_pos = ee_state[0]
        error = np.linalg.norm(np.array(current_pos) - np.array(position))
        
        return error < 0.03
    
    def _move_to_pose(
        self,
        position: Tuple[float, float, float],
        orientation: Tuple[float, float, float, float],
        max_steps: int = 100,
        threshold: float = 0.025,
    ) -> bool:
        """使用 IK 移动到目标姿态"""
        # 计算 IK
        joint_positions = p.calculateInverseKinematics(
            self.robot_id,
            self.end_effector_link,
            position,
            maxNumIterations=100,
        )
        
        # 直接设置关节状态
        for i, joint_idx in enumerate(self.arm_joints):
            if i < len(joint_positions):
                p.resetJointState(
                    self.robot_id, 
                    joint_idx, 
                    joint_positions[i],
                    targetVelocity=0
                )
        
        # 设置位置控制以保持关节位置
        for i, joint_idx in enumerate(self.arm_joints):
            if i < len(joint_positions):
                p.setJointMotorControl2(
                    self.robot_id,
                    joint_idx,
                    p.POSITION_CONTROL,
                    targetPosition=joint_positions[i],
                    force=500,
                    maxVelocity=0.1,
                )
        
        # 检查是否到达
        ee_state = p.getLinkState(self.robot_id, self.end_effector_link)
        current_pos = ee_state[0]
        error = np.linalg.norm(np.array(current_pos) - np.array(position))
        
        return error < threshold
    
    def _set_gripper(self, width: float, force: float = 20.0):
        """设置夹爪开度"""
        target_pos = width / 2  # 每个手指移动一半距离
        
        for joint_idx in self.gripper_joints:
            p.setJointMotorControl2(
                self.robot_id,
                joint_idx,
                p.POSITION_CONTROL,
                targetPosition=target_pos,
                force=force,
            )
    
    def _step_simulation(self, steps: int = 1):
        """仿真前进"""
        for _ in range(steps):
            p.stepSimulation()
            if self.gui:
                time.sleep(self.time_step)
    
    def _check_grasp(self) -> Optional[int]:
        """检查是否抓住了物体"""
        for obj_id in self.objects:
            contacts = p.getContactPoints(self.robot_id, obj_id)
            if len(contacts) > 0:
                # 检查是否有足够的接触点（简化判断）
                # 获取夹爪相关链接的接触
                gripper_link_contacts = [c for c in contacts if c[3] >= 8]  # 链接8及以上是夹爪部分
                if len(gripper_link_contacts) >= 1:
                    # 检查物体高度是否高于桌面（说明被抬起）
                    obj_pos, _ = p.getBasePositionAndOrientation(obj_id)
                    if obj_pos[2] > self.objects[obj_id].position[2] + 0.01:
                        return obj_id
                    # 或者有多个接触点
                    if len(gripper_link_contacts) >= 2:
                        return obj_id
        return None
    
    def _get_observation(self) -> Dict[str, Any]:
        """获取观察"""
        rgb, depth = self.get_camera_image()
        
        # 获取物体状态
        objects_state = {}
        for obj_id, obj_info in self.objects.items():
            pos, orn = p.getBasePositionAndOrientation(obj_id)
            objects_state[obj_id] = {
                "name": obj_info.name,
                "category": obj_info.category,
                "position": pos,
                "orientation": orn,
            }
        
        return {
            "rgb": rgb,
            "depth": depth,
            "objects": objects_state,
        }
    
    def get_object_position(self, obj_id: int) -> Tuple[float, float, float]:
        """获取物体位置"""
        pos, _ = p.getBasePositionAndOrientation(obj_id)
        return pos
    
    def close(self):
        """关闭环境"""
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None


# 便捷函数
def create_grasp_env(gui: bool = True) -> PyBulletGraspEnv:
    """创建抓取仿真环境"""
    return PyBulletGraspEnv(gui=gui)
