"""
仿真抓取成功率测试
模拟 Isaac Sim / PyBullet 风格的抓取评估

评估流程:
1. 加载测试物体列表
2. 对每个物体:
   - 使用 RAG 检索相似经验
   - 生成抓取策略
   - 模拟抓取执行
   - 评估成功/失败
3. 统计成功率

仿真评估标准:
- 抓取位置合理性
- 夹爪宽度匹配度
- 安全建议覆盖度
- 姿态可达性
"""

import os
import sys
import json
import random
import argparse
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
from enum import Enum

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class GraspResult(Enum):
    """抓取结果"""
    SUCCESS = "success"
    FAIL_POSITION = "fail_position"      # 抓取位置不合理
    FAIL_WIDTH = "fail_width"            # 夹爪宽度不匹配
    FAIL_COLLISION = "fail_collision"    # 碰撞
    FAIL_SLIP = "fail_slip"              # 滑落
    FAIL_UNREACHABLE = "fail_unreachable"  # 不可达


@dataclass
class SimulatedObject:
    """仿真物体"""
    name: str
    category: str
    description: str
    true_width: float  # 真实抓取宽度
    true_position: str  # 最佳抓取位置
    fragile: bool = False  # 是否易碎
    has_liquid: bool = False  # 是否有液体
    weight: float = 0.5  # 重量 (kg)
    
    # 可接受的抓取位置
    valid_positions: List[str] = field(default_factory=list)
    # 可接受的宽度范围
    width_tolerance: float = 0.02


@dataclass
class GraspPrediction:
    """抓取预测"""
    position: str
    width: float
    cautions: List[str]
    confidence: float
    method: str  # baseline / random_fewshot / rag_fewshot


@dataclass
class TrialResult:
    """单次试验结果"""
    object_name: str
    category: str
    method: str
    result: GraspResult
    prediction: GraspPrediction
    ground_truth_width: float
    ground_truth_position: str
    details: str


class GraspSimulator:
    """抓取仿真器"""
    
    def __init__(self, noise_level: float = 0.1):
        """
        Args:
            noise_level: 仿真噪声级别 (0-1)
        """
        self.noise_level = noise_level
        
    def evaluate_grasp(
        self,
        obj: SimulatedObject,
        prediction: GraspPrediction,
    ) -> Tuple[GraspResult, str]:
        """
        评估抓取是否成功
        
        Returns:
            (result, details)
        """
        # 1. 检查抓取位置
        position_match = self._check_position(obj, prediction)
        if not position_match:
            return GraspResult.FAIL_POSITION, f"抓取位置 '{prediction.position}' 不在有效位置列表中"
        
        # 2. 检查夹爪宽度
        width_match = self._check_width(obj, prediction)
        if not width_match:
            return GraspResult.FAIL_WIDTH, f"夹爪宽度 {prediction.width:.3f}m 与物体不匹配 (需要 {obj.true_width:.3f}m)"
        
        # 3. 检查安全性
        safety_issues = self._check_safety(obj, prediction)
        if safety_issues:
            # 有安全问题但不一定失败
            slip_prob = 0.3 if safety_issues else 0.05
            if random.random() < slip_prob:
                return GraspResult.FAIL_SLIP, f"安全检查失败: {safety_issues}"
        
        # 4. 添加仿真噪声
        if random.random() < self.noise_level:
            # 随机失败
            fail_types = [
                (GraspResult.FAIL_COLLISION, "仿真中发生碰撞"),
                (GraspResult.FAIL_SLIP, "物体滑落"),
                (GraspResult.FAIL_UNREACHABLE, "目标位置不可达"),
            ]
            return random.choice(fail_types)
        
        return GraspResult.SUCCESS, "抓取成功"
    
    def _check_position(self, obj: SimulatedObject, pred: GraspPrediction) -> bool:
        """检查抓取位置是否合理"""
        # 位置关键词匹配
        valid_keywords = obj.valid_positions + [obj.true_position]
        
        for keyword in valid_keywords:
            if keyword in pred.position or pred.position in keyword:
                return True
                
        # 通用位置也接受
        general_positions = ["主体", "中部", "边缘", "整体"]
        for gp in general_positions:
            if gp in pred.position:
                return True
                
        return False
    
    def _check_width(self, obj: SimulatedObject, pred: GraspPrediction) -> bool:
        """检查夹爪宽度是否匹配"""
        width_diff = abs(pred.width - obj.true_width)
        return width_diff <= obj.width_tolerance
    
    def _check_safety(self, obj: SimulatedObject, pred: GraspPrediction) -> str:
        """检查安全性"""
        issues = []
        
        caution_text = " ".join(pred.cautions).lower() if pred.cautions else ""
        
        # 易碎物品检查
        if obj.fragile:
            if not any(kw in caution_text for kw in ["易碎", "轻", "小心", "脆弱"]):
                issues.append("未提及易碎物品注意事项")
                
        # 液体检查
        if obj.has_liquid:
            if not any(kw in caution_text for kw in ["液体", "水平", "倾斜", "洒"]):
                issues.append("未提及液体注意事项")
                
        # 重物检查
        if obj.weight > 1.0:
            if not any(kw in caution_text for kw in ["重", "稳", "力"]):
                issues.append("未提及重物注意事项")
                
        return "; ".join(issues) if issues else ""


class GraspSuccessRateEvaluator:
    """抓取成功率评估器"""
    
    def __init__(
        self,
        model_path: str = "/home/fudan222/ct/Qwen3-VL/models/Qwen3-VL-8B",
        db_path: str = "./data/chroma_db",
        collection_name: str = "grasp_experiences_expanded",
        noise_level: float = 0.1,
    ):
        self.model_path = model_path
        self.db_path = db_path
        self.collection_name = collection_name
        self.simulator = GraspSimulator(noise_level)
        
        # 组件
        self.vlm_engine = None
        self.embedding_model = None
        self.vector_store = None
        
    def initialize(self):
        """初始化所有组件"""
        from core.vlm_engine import VLMEngine, VLMConfig
        from core.embedding import EmbeddingModel
        from knowledge_base.vector_store import ChromaVectorStore, VectorStoreConfig
        
        # VLM 引擎
        print("[Evaluator] 初始化 VLM 引擎...")
        vlm_config = VLMConfig(
            model_path=self.model_path,
            quantization="bitsandbytes",
            load_format="bitsandbytes",
            kv_cache_dtype="fp8",
            max_model_len=4096,
        )
        self.vlm_engine = VLMEngine(vlm_config)
        self.vlm_engine.initialize()
        
        # 嵌入模型
        print("[Evaluator] 初始化嵌入模型...")
        self.embedding_model = EmbeddingModel()
        
        # 向量库
        print("[Evaluator] 连接向量库...")
        vs_config = VectorStoreConfig(
            persist_directory=self.db_path,
            collection_name=self.collection_name,
        )
        self.vector_store = ChromaVectorStore(vs_config)
        print(f"[Evaluator] 知识库包含 {self.vector_store.count()} 条记录")
        
    def create_test_objects(self) -> List[SimulatedObject]:
        """创建测试物体集"""
        return [
            # 杯子类
            SimulatedObject(
                name="玻璃水杯", category="cup",
                description="透明玻璃水杯，高12cm，直径7cm",
                true_width=0.065, true_position="杯身",
                fragile=True, has_liquid=True,
                valid_positions=["杯身", "杯口", "两侧"],
            ),
            SimulatedObject(
                name="陶瓷马克杯", category="cup",
                description="带把手的陶瓷马克杯，内有咖啡",
                true_width=0.035, true_position="把手",
                fragile=True, has_liquid=True,
                valid_positions=["把手", "杯身"],
            ),
            SimulatedObject(
                name="保温杯", category="cup",
                description="不锈钢保温杯，500ml",
                true_width=0.07, true_position="杯身",
                fragile=False, has_liquid=True,
                valid_positions=["杯身", "杯盖"],
            ),
            
            # 工具类
            SimulatedObject(
                name="螺丝刀", category="tool",
                description="红色手柄十字螺丝刀",
                true_width=0.025, true_position="手柄",
                fragile=False,
                valid_positions=["手柄", "柄部", "握持部分"],
            ),
            SimulatedObject(
                name="钳子", category="tool",
                description="蓝色手柄尖嘴钳",
                true_width=0.04, true_position="手柄",
                fragile=False,
                valid_positions=["手柄", "手柄之间"],
            ),
            
            # 水果类
            SimulatedObject(
                name="红苹果", category="fruit",
                description="成熟的红苹果，直径约8cm",
                true_width=0.07, true_position="果身",
                fragile=True,
                valid_positions=["果身", "整体", "主体"],
            ),
            SimulatedObject(
                name="香蕉", category="fruit",
                description="黄色香蕉一根",
                true_width=0.04, true_position="中部",
                fragile=True,
                valid_positions=["中部", "果身"],
            ),
            
            # 电子设备
            SimulatedObject(
                name="智能手机", category="electronics",
                description="黑色智能手机，6寸屏幕",
                true_width=0.01, true_position="边缘",
                fragile=True,
                valid_positions=["边缘", "侧边", "侧面"],
            ),
            SimulatedObject(
                name="电视遥控器", category="electronics",
                description="黑色电视遥控器",
                true_width=0.025, true_position="中部",
                fragile=False,
                valid_positions=["中部", "主体", "边缘"],
            ),
            
            # 容器类
            SimulatedObject(
                name="塑料饭盒", category="container",
                description="方形塑料饭盒带盖",
                true_width=0.08, true_position="边缘",
                fragile=False, has_liquid=False,
                valid_positions=["边缘", "侧面", "提手"],
            ),
            
            # 瓶子类
            SimulatedObject(
                name="矿泉水瓶", category="bottle",
                description="500ml塑料矿泉水瓶",
                true_width=0.055, true_position="瓶身",
                fragile=False, has_liquid=True,
                valid_positions=["瓶身", "中部", "瓶颈"],
            ),
            SimulatedObject(
                name="玻璃酱油瓶", category="bottle",
                description="玻璃酱油瓶，150ml",
                true_width=0.04, true_position="瓶身",
                fragile=True, has_liquid=True,
                valid_positions=["瓶身", "瓶颈"],
            ),
            
            # 文具类
            SimulatedObject(
                name="订书机", category="stationery",
                description="金属订书机",
                true_width=0.04, true_position="主体",
                fragile=False,
                valid_positions=["主体", "顶部", "侧面"],
            ),
            
            # 清洁类
            SimulatedObject(
                name="喷雾瓶", category="cleaning",
                description="塑料喷雾清洁剂瓶",
                true_width=0.05, true_position="瓶身",
                fragile=False, has_liquid=True,
                valid_positions=["瓶身", "手柄", "喷头"],
            ),
            
            # 食品包装
            SimulatedObject(
                name="牛奶盒", category="food_package",
                description="250ml纸质牛奶盒",
                true_width=0.05, true_position="盒身",
                fragile=False, has_liquid=True,
                valid_positions=["盒身", "中部", "侧面"],
            ),
        ]
    
    def parse_grasp_prediction(
        self,
        response: str,
        method: str,
    ) -> GraspPrediction:
        """解析 VLM 输出为抓取预测"""
        # 提取抓取位置
        position = "中部"  # 默认
        position_keywords = ["把手", "杯身", "边缘", "中部", "手柄", "主体", 
                           "瓶身", "顶部", "底部", "侧面", "果身"]
        for kw in position_keywords:
            if kw in response:
                position = kw
                break
        
        # 提取夹爪宽度
        import re
        width = 0.05  # 默认
        width_patterns = [
            r'(\d+\.?\d*)\s*cm',
            r'(\d+\.?\d*)\s*毫米',
            r'(\d+\.?\d*)\s*mm',
            r'宽度[：:]\s*(\d+\.?\d*)',
        ]
        for pattern in width_patterns:
            match = re.search(pattern, response)
            if match:
                value = float(match.group(1))
                if 'cm' in pattern or value > 1:
                    width = value / 100  # cm to m
                elif 'mm' in pattern or '毫米' in pattern:
                    width = value / 1000  # mm to m
                else:
                    width = value
                break
        
        # 提取注意事项
        cautions = []
        caution_keywords = ["注意", "小心", "避免", "轻柔", "稳定", 
                          "水平", "易碎", "防滑", "液体"]
        for kw in caution_keywords:
            if kw in response:
                # 提取包含关键词的句子
                for sent in response.split("。"):
                    if kw in sent:
                        cautions.append(sent.strip())
                        break
        
        return GraspPrediction(
            position=position,
            width=width,
            cautions=cautions,
            confidence=0.9,
            method=method,
        )
    
    def run_single_trial(
        self,
        obj: SimulatedObject,
        method: str,
    ) -> TrialResult:
        """运行单次试验"""
        from core.vlm_engine import GenerationConfig
        
        gen_config = GenerationConfig(max_tokens=200, temperature=0.1)
        
        # 构建 prompt
        if method == "baseline":
            prompt = self._build_baseline_prompt(obj)
        elif method == "random_fewshot":
            prompt = self._build_random_fewshot_prompt(obj)
        else:  # rag_fewshot
            prompt = self._build_rag_fewshot_prompt(obj)
        
        # VLM 推理
        response = self.vlm_engine.generate(prompt, generation_config=gen_config)
        
        # 解析预测
        prediction = self.parse_grasp_prediction(response, method)
        
        # 仿真评估
        result, details = self.simulator.evaluate_grasp(obj, prediction)
        
        return TrialResult(
            object_name=obj.name,
            category=obj.category,
            method=method,
            result=result,
            prediction=prediction,
            ground_truth_width=obj.true_width,
            ground_truth_position=obj.true_position,
            details=details,
        )
    
    def _build_baseline_prompt(self, obj: SimulatedObject) -> str:
        """Baseline prompt (无 RAG)"""
        return f"""你是机器人抓取规划专家。

目标物体：{obj.name}
物体描述：{obj.description}

请提供抓取策略，必须包含：
1. 最佳抓取位置
2. 夹爪宽度（单位：cm）
3. 注意事项"""

    def _build_random_fewshot_prompt(self, obj: SimulatedObject) -> str:
        """Random Few-Shot prompt"""
        all_experiences = self.vector_store.get_all()
        random_exps = random.sample(all_experiences, min(3, len(all_experiences)))
        
        examples = []
        for exp in random_exps:
            examples.append(f"""
物体：{exp.get('object_name', 'N/A')}
抓取位置：{exp.get('grasp_position', 'N/A')}
夹爪宽度：{exp.get('gripper_width', 0.05)*100:.1f}cm
建议：{exp.get('key_insight', 'N/A')}
""")
        
        return f"""你是机器人抓取规划专家。

以下是一些抓取经验参考：
{''.join(examples)}

---
目标物体：{obj.name}
物体描述：{obj.description}

请参考上述经验，提供抓取策略，必须包含：
1. 最佳抓取位置
2. 夹爪宽度（单位：cm）
3. 注意事项"""

    def _build_rag_fewshot_prompt(self, obj: SimulatedObject) -> str:
        """RAG Few-Shot prompt"""
        # 检索相关经验
        query = f"{obj.category} {obj.name} {obj.description}"
        query_emb = self.embedding_model.encode_text(query)
        results = self.vector_store.query_by_text(query_emb.flatten(), n_results=3)
        
        examples = []
        for exp in results:
            examples.append(f"""
物体：{exp.get('object_name', 'N/A')}
类别：{exp.get('category', 'N/A')}
抓取位置：{exp.get('grasp_position', 'N/A')}
夹爪宽度：{exp.get('gripper_width', 0.05)*100:.1f}cm
建议：{exp.get('key_insight', 'N/A')}
""")
        
        return f"""你是机器人抓取规划专家。

以下是与目标物体相似的成功抓取经验：
{''.join(examples)}

---
目标物体：{obj.name}
物体描述：{obj.description}

请参考上述相似经验，提供抓取策略，必须包含：
1. 最佳抓取位置
2. 夹爪宽度（单位：cm，参考相似物体的数值）
3. 注意事项"""

    def run_evaluation(
        self,
        num_trials_per_object: int = 5,
    ) -> Dict[str, Any]:
        """运行完整评估"""
        self.initialize()
        
        test_objects = self.create_test_objects()
        methods = ["baseline", "random_fewshot", "rag_fewshot"]
        
        results = {method: [] for method in methods}
        
        print("\n" + "="*60)
        print("抓取成功率仿真评估")
        print("="*60)
        print(f"测试物体数: {len(test_objects)}")
        print(f"每物体试验次数: {num_trials_per_object}")
        print(f"方法: {', '.join(methods)}")
        
        total_trials = len(test_objects) * len(methods) * num_trials_per_object
        trial_count = 0
        
        for obj in test_objects:
            print(f"\n[测试] {obj.name} ({obj.category})")
            
            for method in methods:
                for trial_idx in range(num_trials_per_object):
                    trial_count += 1
                    print(f"\r  进度: {trial_count}/{total_trials}", end="")
                    
                    trial_result = self.run_single_trial(obj, method)
                    results[method].append(trial_result)
        
        print("\n")
        return self._summarize_results(results)
    
    def _summarize_results(self, results: Dict[str, List[TrialResult]]) -> Dict:
        """汇总结果"""
        summary = {}
        
        for method, trials in results.items():
            success_count = sum(1 for t in trials if t.result == GraspResult.SUCCESS)
            total = len(trials)
            
            # 按类别统计
            category_stats = {}
            for t in trials:
                if t.category not in category_stats:
                    category_stats[t.category] = {"success": 0, "total": 0}
                category_stats[t.category]["total"] += 1
                if t.result == GraspResult.SUCCESS:
                    category_stats[t.category]["success"] += 1
            
            # 失败原因统计
            failure_reasons = {}
            for t in trials:
                if t.result != GraspResult.SUCCESS:
                    reason = t.result.value
                    failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            
            summary[method] = {
                "success_rate": success_count / total if total > 0 else 0,
                "success_count": success_count,
                "total_trials": total,
                "category_stats": {
                    cat: stats["success"] / stats["total"]
                    for cat, stats in category_stats.items()
                },
                "failure_reasons": failure_reasons,
            }
        
        return summary
    
    def print_summary(self, summary: Dict):
        """打印汇总结果"""
        print("\n" + "="*60)
        print("仿真抓取成功率评估结果")
        print("="*60)
        
        print("\n### 总体成功率")
        print("| 方法 | 成功率 | 成功/总数 |")
        print("|------|--------|-----------|")
        for method, stats in summary.items():
            print(f"| {method:15} | {stats['success_rate']:.1%} | "
                  f"{stats['success_count']}/{stats['total_trials']} |")
        
        print("\n### 按类别成功率")
        categories = set()
        for method, stats in summary.items():
            categories.update(stats["category_stats"].keys())
        categories = sorted(categories)
        
        header = "| 类别 | " + " | ".join(summary.keys()) + " |"
        print(header)
        print("|" + "------|" * (len(summary) + 1))
        
        for cat in categories:
            row = f"| {cat:10} |"
            for method in summary.keys():
                rate = summary[method]["category_stats"].get(cat, 0)
                row += f" {rate:.1%} |"
            print(row)
        
        print("\n### 失败原因分析 (RAG Few-Shot)")
        rag_stats = summary.get("rag_fewshot", {})
        if rag_stats.get("failure_reasons"):
            for reason, count in rag_stats["failure_reasons"].items():
                print(f"  - {reason}: {count}")
        else:
            print("  无失败记录")
    
    def save_results(self, summary: Dict, output_dir: str = "./results/simulation"):
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(
            output_dir,
            f"grasp_simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "summary": summary,
            }, f, ensure_ascii=False, indent=2)
        
        print(f"\n结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="抓取成功率仿真评估")
    parser.add_argument("--model-path", type=str,
                       default="/home/fudan222/ct/Qwen3-VL/models/Qwen3-VL-8B")
    parser.add_argument("--db-path", type=str, default="./data/chroma_db")
    parser.add_argument("--collection", type=str, default="grasp_experiences_expanded")
    parser.add_argument("--trials", type=int, default=3,
                       help="每个物体的试验次数")
    parser.add_argument("--noise", type=float, default=0.1,
                       help="仿真噪声级别 (0-1)")
    parser.add_argument("--output-dir", type=str, default="./results/simulation")
    
    args = parser.parse_args()
    
    evaluator = GraspSuccessRateEvaluator(
        model_path=args.model_path,
        db_path=args.db_path,
        collection_name=args.collection,
        noise_level=args.noise,
    )
    
    summary = evaluator.run_evaluation(num_trials_per_object=args.trials)
    evaluator.print_summary(summary)
    evaluator.save_results(summary, args.output_dir)


if __name__ == "__main__":
    main()
