"""
RAG vs 无RAG 对比实验
验证 RAG 记忆检索对抓取规划质量的提升

实验设计:
- Baseline: 纯 VLM 推理 (无任何上下文)
- Method A: VLM + 随机 Few-Shot
- Method B: VLM + RAG Few-Shot (本方法)

评估指标:
- 输出质量 (人工评估 1-5 分)
- 抓取姿态合理性
- 安全提示完整性
- 推理延迟
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import random

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class ComparisonConfig:
    """对比实验配置"""
    model_path: str = "/home/fudan222/ct/Qwen3-VL/models/Qwen3-VL-8B"
    db_path: str = "./data/chroma_db"
    collection_name: str = "grasp_experiences"
    max_tokens: int = 200
    temperature: float = 0.1
    num_few_shot: int = 3
    output_dir: str = "./results/comparison"


@dataclass 
class TestCase:
    """测试用例"""
    object_name: str
    object_description: str
    task: str
    expected_keywords: List[str]  # 期望出现的关键词


def create_test_cases() -> List[TestCase]:
    """创建测试用例"""
    return [
        TestCase(
            object_name="玻璃杯",
            object_description="透明玻璃水杯，高约12cm",
            task="将杯子从桌面移动到托盘",
            expected_keywords=["易碎", "轻", "两侧", "杯身", "小心"],
        ),
        TestCase(
            object_name="螺丝刀",
            object_description="红色手柄的十字螺丝刀",
            task="递给操作员使用",
            expected_keywords=["手柄", "握持", "递送", "方向"],
        ),
        TestCase(
            object_name="苹果",
            object_description="红色苹果，直径约8cm",
            task="放入水果篮",
            expected_keywords=["球形", "轻柔", "不要压坏", "力度"],
        ),
        TestCase(
            object_name="手机",
            object_description="黑色智能手机，约15cm x 7cm",
            task="放到充电座上",
            expected_keywords=["平面", "边缘", "屏幕", "轻放"],
        ),
        TestCase(
            object_name="马克杯",
            object_description="带把手的红色陶瓷马克杯，内有液体",
            task="端给用户",
            expected_keywords=["把手", "稳定", "液体", "不要倾斜", "水平"],
        ),
    ]


class RAGComparison:
    """RAG 对比实验"""
    
    def __init__(self, config: Optional[ComparisonConfig] = None):
        self.config = config or ComparisonConfig()
        self.vlm_engine = None
        self.embedding_model = None
        self.vector_store = None
        
    def initialize(self):
        """初始化所有组件"""
        from core.vlm_engine import VLMEngine, VLMConfig
        from core.embedding import EmbeddingModel
        from knowledge_base.vector_store import ChromaVectorStore, VectorStoreConfig
        
        # VLM 引擎
        print("[Comparison] 初始化 VLM 引擎...")
        vlm_config = VLMConfig(
            model_path=self.config.model_path,
            quantization="bitsandbytes",
            load_format="bitsandbytes",
            kv_cache_dtype="fp8",
            max_model_len=4096,
        )
        self.vlm_engine = VLMEngine(vlm_config)
        self.vlm_engine.initialize()
        
        # 嵌入模型
        print("[Comparison] 初始化嵌入模型...")
        self.embedding_model = EmbeddingModel()
        
        # 向量库
        print("[Comparison] 连接向量库...")
        vs_config = VectorStoreConfig(
            persist_directory=self.config.db_path,
            collection_name=self.config.collection_name,
        )
        self.vector_store = ChromaVectorStore(vs_config)
        
    def build_baseline_prompt(self, test_case: TestCase) -> str:
        """构建 baseline prompt (无 RAG)"""
        return f"""你是机器人抓取规划专家。

任务：{test_case.task}
目标物体：{test_case.object_name}
物体描述：{test_case.object_description}

请提供抓取策略，包括：
1. 最佳抓取位置
2. 夹爪宽度建议
3. 注意事项"""

    def build_random_fewshot_prompt(
        self, 
        test_case: TestCase, 
        all_experiences: List[Dict],
    ) -> str:
        """构建随机 Few-Shot prompt"""
        # 随机选择几个经验
        random_exps = random.sample(
            all_experiences, 
            min(self.config.num_few_shot, len(all_experiences))
        )
        
        examples = []
        for exp in random_exps:
            examples.append(f"""
物体：{exp.get('object_name', 'N/A')}
类别：{exp.get('category', 'N/A')}
抓取建议：{exp.get('key_insight', 'N/A')}
""")
        
        return f"""你是机器人抓取规划专家。

以下是一些抓取经验参考：
{''.join(examples)}

---
任务：{test_case.task}
目标物体：{test_case.object_name}
物体描述：{test_case.object_description}

请根据上述经验，提供抓取策略，包括：
1. 最佳抓取位置
2. 夹爪宽度建议
3. 注意事项"""

    def build_rag_fewshot_prompt(
        self, 
        test_case: TestCase,
    ) -> str:
        """构建 RAG Few-Shot prompt"""
        # 检索相关经验
        query = f"{test_case.object_name} {test_case.object_description}"
        query_emb = self.embedding_model.encode_text(query)
        results = self.vector_store.query_by_text(
            query_emb.flatten(), 
            n_results=self.config.num_few_shot
        )
        
        examples = []
        for exp in results:
            examples.append(f"""
物体：{exp.get('object_name', 'N/A')}
类别：{exp.get('category', 'N/A')}
描述：{exp.get('description', 'N/A')}
抓取建议：{exp.get('key_insight', 'N/A')}
夹爪宽度：{exp.get('gripper_width', 'N/A')}m
""")
        
        return f"""你是机器人抓取规划专家。

以下是与目标物体相似的成功抓取经验：
{''.join(examples)}

---
任务：{test_case.task}
目标物体：{test_case.object_name}
物体描述：{test_case.object_description}

请根据上述相似经验，提供抓取策略，包括：
1. 最佳抓取位置
2. 夹爪宽度建议（参考相似物体的参数）
3. 注意事项"""

    def evaluate_response(
        self, 
        response: str, 
        expected_keywords: List[str],
    ) -> Dict[str, Any]:
        """评估响应质量"""
        # 关键词命中率
        hits = sum(1 for kw in expected_keywords if kw in response)
        keyword_coverage = hits / len(expected_keywords) if expected_keywords else 0
        
        # 响应长度
        response_length = len(response)
        
        # 是否包含结构化内容
        has_position = any(kw in response for kw in ["位置", "抓取点", "夹取"])
        has_width = any(kw in response for kw in ["宽度", "开口", "夹爪", "cm", "mm"])
        has_caution = any(kw in response for kw in ["注意", "小心", "避免", "轻柔"])
        
        completeness = (int(has_position) + int(has_width) + int(has_caution)) / 3
        
        return {
            "keyword_coverage": keyword_coverage,
            "keyword_hits": hits,
            "keyword_total": len(expected_keywords),
            "response_length": response_length,
            "has_position": has_position,
            "has_width": has_width,
            "has_caution": has_caution,
            "completeness": completeness,
        }
        
    def run_comparison(self) -> Dict[str, Any]:
        """运行对比实验"""
        from core.vlm_engine import GenerationConfig
        
        self.initialize()
        
        test_cases = create_test_cases()
        gen_config = GenerationConfig(
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        
        # 获取所有经验用于随机采样
        all_experiences = self.vector_store.get_all()
        
        results = {
            "baseline": {"metrics": [], "responses": []},
            "random_fewshot": {"metrics": [], "responses": []},
            "rag_fewshot": {"metrics": [], "responses": []},
        }
        
        print("\n" + "="*60)
        print("RAG vs 无RAG 对比实验")
        print("="*60)
        
        for i, tc in enumerate(test_cases):
            print(f"\n[测试 {i+1}/{len(test_cases)}] {tc.object_name}")
            
            # Baseline
            print("  - Baseline...")
            prompt = self.build_baseline_prompt(tc)
            start = time.time()
            response = self.vlm_engine.generate(prompt, generation_config=gen_config)
            latency = time.time() - start
            metrics = self.evaluate_response(response, tc.expected_keywords)
            metrics["latency"] = latency
            results["baseline"]["metrics"].append(metrics)
            results["baseline"]["responses"].append({
                "object": tc.object_name,
                "response": response,
            })
            
            # Random Few-Shot
            print("  - Random Few-Shot...")
            prompt = self.build_random_fewshot_prompt(tc, all_experiences)
            start = time.time()
            response = self.vlm_engine.generate(prompt, generation_config=gen_config)
            latency = time.time() - start
            metrics = self.evaluate_response(response, tc.expected_keywords)
            metrics["latency"] = latency
            results["random_fewshot"]["metrics"].append(metrics)
            results["random_fewshot"]["responses"].append({
                "object": tc.object_name,
                "response": response,
            })
            
            # RAG Few-Shot
            print("  - RAG Few-Shot...")
            prompt = self.build_rag_fewshot_prompt(tc)
            start = time.time()
            response = self.vlm_engine.generate(prompt, generation_config=gen_config)
            latency = time.time() - start
            metrics = self.evaluate_response(response, tc.expected_keywords)
            metrics["latency"] = latency
            results["rag_fewshot"]["metrics"].append(metrics)
            results["rag_fewshot"]["responses"].append({
                "object": tc.object_name,
                "response": response,
            })
            
        return results
        
    def summarize_results(self, results: Dict) -> Dict[str, Dict]:
        """汇总结果"""
        import numpy as np
        
        summary = {}
        for method, data in results.items():
            metrics = data["metrics"]
            summary[method] = {
                "keyword_coverage": np.mean([m["keyword_coverage"] for m in metrics]),
                "completeness": np.mean([m["completeness"] for m in metrics]),
                "avg_latency": np.mean([m["latency"] for m in metrics]),
                "has_position_rate": np.mean([m["has_position"] for m in metrics]),
                "has_width_rate": np.mean([m["has_width"] for m in metrics]),
                "has_caution_rate": np.mean([m["has_caution"] for m in metrics]),
            }
        return summary
        
    def print_summary(self, summary: Dict):
        """打印汇总"""
        print("\n" + "="*60)
        print("对比实验结果汇总")
        print("="*60)
        
        print("\n| 方法 | 关键词覆盖 | 完整性 | 位置 | 宽度 | 注意事项 | 延迟(s) |")
        print("|------|-----------|--------|------|------|---------|---------|")
        
        for method, m in summary.items():
            print(f"| {method:15} | {m['keyword_coverage']:.1%} | "
                  f"{m['completeness']:.1%} | {m['has_position_rate']:.1%} | "
                  f"{m['has_width_rate']:.1%} | {m['has_caution_rate']:.1%} | "
                  f"{m['avg_latency']:.2f} |")
                  
    def save_results(self, results: Dict, summary: Dict):
        """保存结果"""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        output = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "model_path": self.config.model_path,
                "num_few_shot": self.config.num_few_shot,
                "max_tokens": self.config.max_tokens,
            },
            "summary": summary,
            "detailed_results": results,
        }
        
        output_path = os.path.join(
            self.config.output_dir,
            f"rag_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
            
        print(f"\n结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="RAG vs 无RAG 对比实验")
    parser.add_argument("--model-path", type=str, 
                       default="/home/fudan222/ct/Qwen3-VL/models/Qwen3-VL-8B")
    parser.add_argument("--output-dir", type=str, default="./results/comparison")
    args = parser.parse_args()
    
    config = ComparisonConfig(
        model_path=args.model_path,
        output_dir=args.output_dir,
    )
    
    comparison = RAGComparison(config)
    results = comparison.run_comparison()
    summary = comparison.summarize_results(results)
    comparison.print_summary(summary)
    comparison.save_results(results, summary)


if __name__ == "__main__":
    main()
