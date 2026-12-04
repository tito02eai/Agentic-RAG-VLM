"""
场景生成器

功能:
1. 生成随机测试场景
2. 生成结构化难度场景 (Easy/Medium/Hard)
3. 生成特定任务场景 (堆叠、排列、遮挡)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import random

from .pybullet_env import PyBulletGraspEnv


class SceneDifficulty(Enum):
    """场景难度"""
    EASY = "easy"        # 单个物体，无遮挡
    MEDIUM = "medium"    # 3-5个物体，轻微遮挡
    HARD = "hard"        # 5-10个物体，密集堆叠
    EXTREME = "extreme"  # 10+物体，复杂空间关系


class SceneType(Enum):
    """场景类型"""
    RANDOM = "random"           # 随机摆放
    CLUSTERED = "clustered"     # 物体聚集
    STACKED = "stacked"         # 堆叠场景
    OCCLUDED = "occluded"       # 遮挡场景
    SORTED = "sorted"           # 整齐排列
    CLUTTERED = "cluttered"     # 杂乱堆放


@dataclass
class SceneConfig:
    """场景配置"""
    num_objects: int
    difficulty: SceneDifficulty
    scene_type: SceneType
    table_region: Tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    table_height: float = 0.625
    include_fragile: bool = False
    object_categories: Optional[List[str]] = None


# 预定义物体类别
OBJECT_CATEGORIES = {
    "kitchen": ["cup", "bowl", "bottle", "mug", "plate", "spoon"],
    "office": ["stapler", "pen", "notebook", "mouse", "phone"],
    "fruit": ["apple", "banana", "orange", "pear", "grape"],
    "toy": ["cube", "ball", "cylinder", "pyramid", "ring"],
    "tool": ["hammer", "screwdriver", "wrench", "plier"],
}

# 物体属性
OBJECT_PROPERTIES = {
    "cup": {"scale": 1.0, "mass": 0.15, "fragile": True, "color": (0.9, 0.9, 0.9, 1)},
    "bowl": {"scale": 1.2, "mass": 0.2, "fragile": True, "color": (0.8, 0.6, 0.4, 1)},
    "bottle": {"scale": 1.0, "mass": 0.3, "fragile": True, "color": (0.2, 0.5, 0.8, 1)},
    "mug": {"scale": 1.0, "mass": 0.2, "fragile": True, "color": (0.9, 0.8, 0.7, 1)},
    "plate": {"scale": 1.5, "mass": 0.3, "fragile": True, "color": (1.0, 1.0, 1.0, 1)},
    "apple": {"scale": 0.8, "mass": 0.15, "fragile": False, "color": (0.9, 0.2, 0.1, 1)},
    "banana": {"scale": 1.0, "mass": 0.12, "fragile": False, "color": (1.0, 0.9, 0.2, 1)},
    "orange": {"scale": 0.9, "mass": 0.18, "fragile": False, "color": (1.0, 0.6, 0.0, 1)},
    "cube": {"scale": 0.8, "mass": 0.1, "fragile": False, "color": (0.2, 0.6, 0.9, 1)},
    "ball": {"scale": 0.7, "mass": 0.08, "fragile": False, "color": (0.9, 0.3, 0.3, 1)},
    "cylinder": {"scale": 0.9, "mass": 0.12, "fragile": False, "color": (0.3, 0.8, 0.3, 1)},
    "box": {"scale": 1.0, "mass": 0.15, "fragile": False, "color": (0.6, 0.4, 0.2, 1)},
}


class SceneGenerator:
    """场景生成器"""
    
    def __init__(self, env: PyBulletGraspEnv, seed: Optional[int] = None):
        """
        Args:
            env: PyBullet 环境
            seed: 随机种子
        """
        self.env = env
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # 默认桌面区域 (调整到机器人可达范围)
        # 机器人基座在 (0, 0, 0)，桌子在 (0.5, 0, 0)
        # 可达范围约 0.3-0.6 在 X 方向，-0.3 到 0.3 在 Y 方向
        self.default_table_region = (0.35, 0.55, -0.2, 0.2)
        self.table_height = 0.625
    
    def generate(self, config: SceneConfig) -> Dict:
        """
        生成场景
        
        Returns:
            场景信息字典
        """
        # 重置环境
        self.env.reset()
        
        # 选择物体类别
        categories = config.object_categories or list(OBJECT_PROPERTIES.keys())
        
        # 根据场景类型生成位置
        positions = self._generate_positions(
            config.num_objects,
            config.scene_type,
            config.table_region or self.default_table_region,
            config.table_height,
        )
        
        # 添加物体
        added_objects = []
        for i, pos in enumerate(positions):
            category = random.choice(categories)
            props = OBJECT_PROPERTIES.get(category, OBJECT_PROPERTIES["box"])
            
            # 是否添加易碎物品
            if props["fragile"] and not config.include_fragile:
                category = random.choice([c for c in categories if not OBJECT_PROPERTIES.get(c, {}).get("fragile", False)] or ["box"])
                props = OBJECT_PROPERTIES.get(category, OBJECT_PROPERTIES["box"])
            
            # 随机旋转
            yaw = np.random.uniform(0, 2 * np.pi)
            orientation = self._euler_to_quaternion(0, 0, yaw)
            
            obj_id = self.env.add_object(
                name=f"{category}_{i}",
                category=category,
                position=pos,
                orientation=orientation,
                scale=props["scale"],
                mass=props["mass"],
                color=props["color"],
                is_fragile=props["fragile"],
            )
            
            added_objects.append({
                "id": obj_id,
                "name": f"{category}_{i}",
                "category": category,
                "position": pos,
                "is_fragile": props["fragile"],
            })
        
        # 等待物体稳定
        self.env._step_simulation(100)
        
        return {
            "config": {
                "num_objects": config.num_objects,
                "difficulty": config.difficulty.value,
                "scene_type": config.scene_type.value,
            },
            "objects": added_objects,
        }
    
    def _generate_positions(
        self,
        num_objects: int,
        scene_type: SceneType,
        region: Tuple[float, float, float, float],
        table_height: float,
    ) -> List[Tuple[float, float, float]]:
        """生成物体位置"""
        x_min, x_max, y_min, y_max = region
        positions = []
        
        if scene_type == SceneType.RANDOM:
            # 随机分布，保证不重叠
            for _ in range(num_objects):
                for attempt in range(100):
                    x = np.random.uniform(x_min, x_max)
                    y = np.random.uniform(y_min, y_max)
                    z = table_height + 0.05
                    
                    # 检查与已有物体的距离
                    valid = True
                    for existing in positions:
                        dist = np.sqrt((x - existing[0])**2 + (y - existing[1])**2)
                        if dist < 0.08:  # 最小间距
                            valid = False
                            break
                    
                    if valid:
                        positions.append((x, y, z))
                        break
        
        elif scene_type == SceneType.CLUSTERED:
            # 聚集在中心区域
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            radius = 0.12
            
            for i in range(num_objects):
                angle = 2 * np.pi * i / num_objects
                r = np.random.uniform(0.02, radius)
                x = center_x + r * np.cos(angle)
                y = center_y + r * np.sin(angle)
                z = table_height + 0.05
                positions.append((x, y, z))
        
        elif scene_type == SceneType.STACKED:
            # 堆叠场景
            base_x = (x_min + x_max) / 2
            base_y = (y_min + y_max) / 2
            
            for i in range(num_objects):
                layer = i // 3  # 每层3个物体
                idx_in_layer = i % 3
                
                x = base_x + (idx_in_layer - 1) * 0.06
                y = base_y
                z = table_height + 0.05 + layer * 0.08
                positions.append((x, y, z))
        
        elif scene_type == SceneType.SORTED:
            # 整齐排列
            cols = int(np.ceil(np.sqrt(num_objects)))
            rows = int(np.ceil(num_objects / cols))
            
            x_step = (x_max - x_min) / (cols + 1)
            y_step = (y_max - y_min) / (rows + 1)
            
            idx = 0
            for row in range(rows):
                for col in range(cols):
                    if idx >= num_objects:
                        break
                    x = x_min + (col + 1) * x_step
                    y = y_min + (row + 1) * y_step
                    z = table_height + 0.05
                    positions.append((x, y, z))
                    idx += 1
        
        elif scene_type == SceneType.CLUTTERED:
            # 杂乱堆放 (密集随机)
            for _ in range(num_objects):
                x = np.random.uniform(x_min, x_max)
                y = np.random.uniform(y_min, y_max)
                z = table_height + 0.05 + np.random.uniform(0, 0.1)
                positions.append((x, y, z))
        
        else:  # OCCLUDED
            # 遮挡场景：后面的物体被前面的挡住
            for i in range(num_objects):
                row = i // 3
                col = i % 3
                x = x_min + 0.1 + row * 0.12
                y = y_min + 0.1 + col * 0.1
                z = table_height + 0.05
                positions.append((x, y, z))
        
        return positions
    
    def _euler_to_quaternion(self, roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
        """欧拉角转四元数"""
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        qw = cr * cp * cy + sr * sp * sy
        
        return (qx, qy, qz, qw)
    
    def generate_easy_scene(self) -> Dict:
        """生成简单场景"""
        config = SceneConfig(
            num_objects=1,
            difficulty=SceneDifficulty.EASY,
            scene_type=SceneType.RANDOM,
            table_region=self.default_table_region,
        )
        return self.generate(config)
    
    def generate_medium_scene(self) -> Dict:
        """生成中等场景"""
        config = SceneConfig(
            num_objects=random.randint(3, 5),
            difficulty=SceneDifficulty.MEDIUM,
            scene_type=random.choice([SceneType.RANDOM, SceneType.SORTED]),
            table_region=self.default_table_region,
        )
        return self.generate(config)
    
    def generate_hard_scene(self) -> Dict:
        """生成困难场景"""
        config = SceneConfig(
            num_objects=random.randint(5, 8),
            difficulty=SceneDifficulty.HARD,
            scene_type=random.choice([SceneType.CLUSTERED, SceneType.STACKED, SceneType.OCCLUDED]),
            table_region=self.default_table_region,
            include_fragile=True,
        )
        return self.generate(config)
    
    def generate_extreme_scene(self) -> Dict:
        """生成极端场景"""
        config = SceneConfig(
            num_objects=random.randint(10, 15),
            difficulty=SceneDifficulty.EXTREME,
            scene_type=SceneType.CLUTTERED,
            table_region=self.default_table_region,
            include_fragile=True,
        )
        return self.generate(config)
    
    def generate_benchmark_scenes(self, num_per_difficulty: int = 10) -> List[Dict]:
        """
        生成标准测试集
        
        Returns:
            场景列表
        """
        scenes = []
        
        for _ in range(num_per_difficulty):
            scenes.append(("easy", self.generate_easy_scene()))
        
        for _ in range(num_per_difficulty):
            scenes.append(("medium", self.generate_medium_scene()))
        
        for _ in range(num_per_difficulty):
            scenes.append(("hard", self.generate_hard_scene()))
        
        return scenes
