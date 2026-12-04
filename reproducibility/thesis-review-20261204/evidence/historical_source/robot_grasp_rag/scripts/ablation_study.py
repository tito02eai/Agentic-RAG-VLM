"""
消融实验 (Ablation Study)
验证各组件对系统性能的贡献

实验设计:
- A: 纯VLM (无RAG) - baseline
- B: 语义检索 + VLM
- C: 视觉检索 + VLM  
- D: 双路检索 + VLM (本方法)
- E: 双路检索 + Few-Shot + VLM (完整方法)

指标:
- 检索准确率 (Recall@K, Precision@K)
- 输出质量 (人工评估 or GPT-4 评估)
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
import numpy as np

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.embedding import EmbeddingModel
from knowledge_base.vector_store import ChromaVectorStore, VectorStoreConfig


@dataclass
class AblationConfig:
    """消融实验配置"""
    db_path: str = "./data/chroma_db"
    collection_name: str = "grasp_experiences"
    top_k: int = 5
    semantic_weight: float = 0.4
    visual_weight: float = 0.6
    output_dir: str = "./results/ablation"


@dataclass
class ExperimentResult:
    """实验结果"""
    method: str
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    precision_at_3: float = 0.0
    mrr: float = 0.0  # Mean Reciprocal Rank
    latency_ms: float = 0.0
    details: List[Dict] = field(default_factory=list)


class AblationStudy:
    """消融实验"""
    
    def __init__(self, config: Optional[AblationConfig] = None):
        self.config = config or AblationConfig()
        self.embedding_model = None
        self.vector_store = None
        
    def initialize(self):
        """初始化模型和向量库"""
        print("[AblationStudy] 初始化嵌入模型...")
        self.embedding_model = EmbeddingModel()
        
        print("[AblationStudy] 连接向量库...")
        vs_config = VectorStoreConfig(
            persist_directory=self.config.db_path,
            collection_name=self.config.collection_name,
        )
        self.vector_store = ChromaVectorStore(vs_config)
        print(f"[AblationStudy] 知识库包含 {self.vector_store.count()} 条记录")
        
    def create_test_queries(self) -> List[Dict[str, Any]]:
        """
        创建测试查询集
        
        每个查询包含:
        - query_text: 查询文本
        - ground_truth_category: 正确的物体类别
        - ground_truth_objects: 正确的物体列表
        """
        return [
            {
                "query_text": "抓取杯子",
                "ground_truth_category": "cup",
                "ground_truth_objects": ["红色马克杯", "白色咖啡杯", "玻璃水杯"],
            },
            {
                "query_text": "拿起工具",
                "ground_truth_category": "tool",
                "ground_truth_objects": ["螺丝刀", "钳子", "扳手"],
            },
            {
                "query_text": "抓取容器",
                "ground_truth_category": "container",
                "ground_truth_objects": ["塑料瓶", "金属罐"],
            },
            {
                "query_text": "拿起食物",
                "ground_truth_category": "food",
                "ground_truth_objects": ["苹果", "香蕉"],
            },
            {
                "query_text": "抓取电子设备",
                "ground_truth_category": "electronics",
                "ground_truth_objects": ["手机", "遥控器"],
            },
            # 更细粒度的查询
            {
                "query_text": "抓取有把手的杯子",
                "ground_truth_category": "cup",
                "ground_truth_objects": ["红色马克杯"],
            },
            {
                "query_text": "抓取透明的容器",
                "ground_truth_category": "cup",
                "ground_truth_objects": ["玻璃水杯", "塑料瓶"],
            },
            {
                "query_text": "拿起细长的工具",
                "ground_truth_category": "tool",
                "ground_truth_objects": ["螺丝刀", "扳手"],
            },
            {
                "query_text": "抓取圆形水果",
                "ground_truth_category": "food",
                "ground_truth_objects": ["苹果"],
            },
            {
                "query_text": "拿起扁平的电子设备",
                "ground_truth_category": "electronics",
                "ground_truth_objects": ["手机", "遥控器"],
            },
        ]
        
    def semantic_only_retrieve(
        self, 
        query_text: str, 
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """方法B: 纯语义检索"""
        start = time.time()
        
        query_emb = self.embedding_model.encode_text(query_text)
        results = self.vector_store.query_by_text(query_emb.flatten(), n_results=top_k)
        
        latency = (time.time() - start) * 1000
        return results, latency
        
    def visual_only_retrieve(
        self,
        query_image,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """方法C: 纯视觉检索"""
        start = time.time()
        
        query_emb = self.embedding_model.encode_image(query_image)
        # 注意: 需要在向量库中存储视觉向量才能做视觉检索
        # 这里简化处理，用文本检索模拟
        results = self.vector_store.query_by_text(query_emb.flatten(), n_results=top_k)
        
        latency = (time.time() - start) * 1000
        return results, latency
        
    def dual_path_retrieve(
        self,
        query_text: str,
        query_image=None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """方法D: 双路检索"""
        start = time.time()
        
        # 语义检索
        text_emb = self.embedding_model.encode_text(query_text)
        semantic_results = self.vector_store.query_by_text(
            text_emb.flatten(), n_results=top_k * 2
        )
        
        # 如果有图像，做视觉重排序
        if query_image is not None:
            visual_emb = self.embedding_model.encode_image(query_image)
            
            # 计算视觉相似度并重排序
            for r in semantic_results:
                if "visual_embedding" in r and r["visual_embedding"]:
                    import json
                    if isinstance(r["visual_embedding"], str):
                        vis_emb = np.array(json.loads(r["visual_embedding"]))
                    else:
                        vis_emb = np.array(r["visual_embedding"])
                    visual_sim = float(np.dot(visual_emb.flatten(), vis_emb.flatten()))
                    # 加权融合
                    r["score"] = (
                        self.config.semantic_weight * r["score"] + 
                        self.config.visual_weight * visual_sim
                    )
                    
            # 重排序
            semantic_results.sort(key=lambda x: x["score"], reverse=True)
            
        latency = (time.time() - start) * 1000
        return semantic_results[:top_k], latency
        
    def calculate_metrics(
        self,
        results: List[Dict],
        ground_truth_objects: List[str],
    ) -> Dict[str, float]:
        """计算检索指标"""
        retrieved_objects = [r.get("object_name", "") for r in results]
        
        # Recall@K
        def recall_at_k(k):
            top_k_objects = retrieved_objects[:k]
            hits = sum(1 for obj in ground_truth_objects if obj in top_k_objects)
            return hits / len(ground_truth_objects) if ground_truth_objects else 0
            
        # Precision@K
        def precision_at_k(k):
            top_k_objects = retrieved_objects[:k]
            hits = sum(1 for obj in top_k_objects if obj in ground_truth_objects)
            return hits / k if k > 0 else 0
            
        # MRR (Mean Reciprocal Rank)
        def mrr():
            for i, obj in enumerate(retrieved_objects):
                if obj in ground_truth_objects:
                    return 1.0 / (i + 1)
            return 0.0
            
        return {
            "recall_at_1": recall_at_k(1),
            "recall_at_3": recall_at_k(3),
            "recall_at_5": recall_at_k(5),
            "precision_at_3": precision_at_k(3),
            "mrr": mrr(),
        }
        
    def run_experiment(self, method: str) -> ExperimentResult:
        """运行单个方法的实验"""
        queries = self.create_test_queries()
        
        all_metrics = {
            "recall_at_1": [],
            "recall_at_3": [],
            "recall_at_5": [],
            "precision_at_3": [],
            "mrr": [],
        }
        all_latencies = []
        details = []
        
        for q in queries:
            # 执行检索
            if method == "semantic":
                results, latency = self.semantic_only_retrieve(
                    q["query_text"], top_k=5
                )
            elif method == "dual_path":
                results, latency = self.dual_path_retrieve(
                    q["query_text"], query_image=None, top_k=5
                )
            else:
                raise ValueError(f"Unknown method: {method}")
                
            # 计算指标
            metrics = self.calculate_metrics(results, q["ground_truth_objects"])
            
            for k, v in metrics.items():
                all_metrics[k].append(v)
            all_latencies.append(latency)
            
            details.append({
                "query": q["query_text"],
                "ground_truth": q["ground_truth_objects"],
                "retrieved": [r.get("object_name", "") for r in results[:5]],
                "metrics": metrics,
                "latency_ms": latency,
            })
            
        # 汇总结果
        return ExperimentResult(
            method=method,
            recall_at_1=np.mean(all_metrics["recall_at_1"]),
            recall_at_3=np.mean(all_metrics["recall_at_3"]),
            recall_at_5=np.mean(all_metrics["recall_at_5"]),
            precision_at_3=np.mean(all_metrics["precision_at_3"]),
            mrr=np.mean(all_metrics["mrr"]),
            latency_ms=np.mean(all_latencies),
            details=details,
        )
        
    def run_all_experiments(self) -> Dict[str, ExperimentResult]:
        """运行所有消融实验"""
        self.initialize()
        
        results = {}
        
        print("\n" + "="*60)
        print("消融实验 (Ablation Study)")
        print("="*60)
        
        # 方法 B: 纯语义检索
        print("\n[实验B] 纯语义检索...")
        results["semantic"] = self.run_experiment("semantic")
        
        # 方法 D: 双路检索 (无视觉输入时退化为语义)
        print("[实验D] 双路检索...")
        results["dual_path"] = self.run_experiment("dual_path")
        
        return results
        
    def print_results(self, results: Dict[str, ExperimentResult]):
        """打印实验结果"""
        print("\n" + "="*60)
        print("实验结果汇总")
        print("="*60)
        
        print("\n| 方法 | Recall@1 | Recall@3 | Recall@5 | P@3 | MRR | 延迟(ms) |")
        print("|------|----------|----------|----------|-----|-----|----------|")
        
        for name, r in results.items():
            print(f"| {name:12} | {r.recall_at_1:.3f} | {r.recall_at_3:.3f} | "
                  f"{r.recall_at_5:.3f} | {r.precision_at_3:.3f} | {r.mrr:.3f} | "
                  f"{r.latency_ms:.1f} |")
                  
    def save_results(self, results: Dict[str, ExperimentResult]):
        """保存实验结果"""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        output = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "db_path": self.config.db_path,
                "top_k": self.config.top_k,
                "semantic_weight": self.config.semantic_weight,
                "visual_weight": self.config.visual_weight,
            },
            "results": {},
        }
        
        for name, r in results.items():
            output["results"][name] = {
                "recall_at_1": r.recall_at_1,
                "recall_at_3": r.recall_at_3,
                "recall_at_5": r.recall_at_5,
                "precision_at_3": r.precision_at_3,
                "mrr": r.mrr,
                "latency_ms": r.latency_ms,
                "details": r.details,
            }
            
        output_path = os.path.join(
            self.config.output_dir, 
            f"ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
            
        print(f"\n结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="消融实验")
    parser.add_argument("--db-path", type=str, default="./data/chroma_db")
    parser.add_argument("--output-dir", type=str, default="./results/ablation")
    args = parser.parse_args()
    
    config = AblationConfig(
        db_path=args.db_path,
        output_dir=args.output_dir,
    )
    
    study = AblationStudy(config)
    results = study.run_all_experiments()
    study.print_results(results)
    study.save_results(results)


if __name__ == "__main__":
    main()
