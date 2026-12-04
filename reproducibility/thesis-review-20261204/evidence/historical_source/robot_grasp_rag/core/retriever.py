"""Core module implementation."""

import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class RetrievalConfig:
    """RetrievalConfig class."""
    top_k: int = 5
    semantic_weight: float = 0.4
    visual_weight: float = 0.6
    min_similarity: float = 0.5
    use_rerank: bool = True


@dataclass
class RetrievalResult:
    """RetrievalResult class."""
    experience_id: str
    object_name: str
    object_description: str
    image_path: str
    grasp_pose: Dict[str, Any]
    semantic_score: float
    visual_score: float
    combined_score: float
    metadata: Dict[str, Any]


class DualPathRetriever:


    """DualPathRetriever class."""
    def __init__(
        self,
        vector_store,  # Note
        embedding_model,  # Note
        config: Optional[RetrievalConfig] = None,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.config = config or RetrievalConfig()
        
    def retrieve(
        self,
        query_image: Image.Image,
        query_text: str,
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """retrieve function."""
        top_k = top_k or self.config.top_k
        start_time = time.time()
        
        # Note

        semantic_results = self._semantic_search(query_text, top_k * 3)
        
        if not semantic_results:
            print("[DualPathRetriever] No retrieval results found")
            return []
            
        # Note

        visual_results = self._visual_search(
            query_image,
            candidate_ids=[r["id"] for r in semantic_results],
        )
        
        # Note

        combined_results = self._combine_scores(
            semantic_results,
            visual_results,
        )
        
        # Note

        filtered_results = [
            r for r in combined_results
            if r.combined_score >= self.config.min_similarity
        ]
        filtered_results.sort(key=lambda x: x.combined_score, reverse=True)
        
        elapsed = time.time() - start_time
        print(f"[DualPathRetriever] Retrieval complete, time: {elapsed*1000:.1f}ms, returns {len(filtered_results[:top_k])}Nresult")
        
        return filtered_results[:top_k]
        
    def _semantic_search(
        self,
        query_text: str,
        n_results: int,
    ) -> List[Dict[str, Any]]:
        """_semantic_search function."""
        # Note

        query_embedding = self.embedding_model.encode_text(query_text)
        
        # Note

        results = self.vector_store.query_by_text(
            query_embedding=query_embedding[0],
            n_results=n_results,
        )
        
        return results
        
    def _visual_search(
        self,
        query_image: Image.Image,
        candidate_ids: List[str],
    ) -> Dict[str, float]:
        """_visual_search function."""
        # Note

        query_embedding = self.embedding_model.encode_image(query_image)
        
        # Note

        visual_scores = {}
        for exp_id in candidate_ids:
            candidate_embedding = self.vector_store.get_visual_embedding(exp_id)
            if candidate_embedding is not None:
                score = np.dot(query_embedding[0], candidate_embedding)
                visual_scores[exp_id] = float(score)
            else:
                visual_scores[exp_id] = 0.0
                
        return visual_scores
        
    def _combine_scores(
        self,
        semantic_results: List[Dict[str, Any]],
        visual_scores: Dict[str, float],
    ) -> List[RetrievalResult]:
        """_combine_scores function."""
        combined = []
        
        for result in semantic_results:
            exp_id = result["id"]
            semantic_score = result.get("score", 0.0)
            visual_score = visual_scores.get(exp_id, 0.0)
            
            # Note

            combined_score = (
                self.config.semantic_weight * semantic_score +
                self.config.visual_weight * visual_score
            )
            
            combined.append(RetrievalResult(
                experience_id=exp_id,
                object_name=result.get("object_name", ""),
                object_description=result.get("description", ""),
                image_path=result.get("image_path", ""),
                grasp_pose=result.get("grasp_pose", {}),
                semantic_score=semantic_score,
                visual_score=visual_score,
                combined_score=combined_score,
                metadata=result.get("metadata", {}),
            ))
            
        return combined
        
    def retrieve_by_category(
        self,
        category: str,
        query_image: Image.Image,
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """retrieve_by_category function."""
        top_k = top_k or self.config.top_k
        
        # Note

        category_results = self.vector_store.query_by_category(category)
        
        if not category_results:
            print(f"[DualPathRetriever] Category '{category}': no results found")
            return []
            
        # Note

        query_embedding = self.embedding_model.encode_image(query_image)[0]
        
        scored_results = []
        for result in category_results:
            visual_embedding = self.vector_store.get_visual_embedding(result["id"])
            if visual_embedding is not None:
                score = np.dot(query_embedding, visual_embedding)
                scored_results.append((result, float(score)))
                
        # Note

        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        # Note

        return [
            RetrievalResult(
                experience_id=r["id"],
                object_name=r.get("object_name", ""),
                object_description=r.get("description", ""),
                image_path=r.get("image_path", ""),
                grasp_pose=r.get("grasp_pose", {}),
                semantic_score=1.0,  # Note
                visual_score=score,
                combined_score=score,
                metadata=r.get("metadata", {}),
            )
            for r, score in scored_results[:top_k]
        ]
        
    def batch_retrieve(
        self,
        queries: List[Tuple[Image.Image, str]],
        top_k: Optional[int] = None,
    ) -> List[List[RetrievalResult]]:
        """batch_retrieve function."""
        return [
            self.retrieve(image, text, top_k)
            for image, text in queries
        ]
