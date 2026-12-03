"""Core module implementation."""

from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image

from .retriever import DualPathRetriever, RetrievalConfig, RetrievalResult
from .affordance_rag import (
    HierarchicalAffordanceAwareRAG,
    AffordanceType,
    AffordanceInfo,
)


class RetrieverType(Enum):


    """RetrieverType class."""
    BASELINE = "baseline"       # Note
    HAA_RAG = "haa_rag"        # Note


@dataclass
class UnifiedRetrievalConfig:
    """UnifiedRetrievalConfig class."""
    retriever_type: RetrieverType = RetrieverType.HAA_RAG
    top_k: int = 5
    
    # Note

    semantic_weight: float = 0.4
    visual_weight: float = 0.6
    min_similarity: float = 0.5
    
    # Note

    category_top_k: int = 30
    affordance_top_k: int = 15
    final_top_k: int = 5
    affordance_threshold: float = 0.3
    
    # Note

    category_weight: float = 0.2
    affordance_weight: float = 0.4
    visual_weight_haa: float = 0.4
    
    # Note

    contrastive_penalty: float = 0.3
    
    # Note

    enable_compression: bool = True


@dataclass
class UnifiedRetrievalResult:
    """UnifiedRetrievalResult class."""
    experience_id: str
    object_name: str
    category: str
    description: str
    grasp_pose: Dict[str, Any]
    combined_score: float
    
    # Note

    affordance_score: Optional[float] = None
    affordance_type: Optional[str] = None
    detail_level: str = "full"
    
    # Note

    semantic_score: float = 0.0
    visual_score: float = 0.0
    
    # Note

    metadata: Dict[str, Any] = field(default_factory=dict)


class UnifiedRetriever:


    """UnifiedRetriever class."""
    def __init__(
        self,
        vector_store,
        embedding_model,
        vlm_client=None,  # Note
        config: Optional[UnifiedRetrievalConfig] = None,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.vlm_client = vlm_client
        self.config = config or UnifiedRetrievalConfig()
        
        # Note

        self._init_retriever()
        
    def _init_retriever(self):
        
        """_init_retriever function."""
        if self.config.retriever_type == RetrieverType.BASELINE:
            baseline_config = RetrievalConfig(
                top_k=self.config.top_k,
                semantic_weight=self.config.semantic_weight,
                visual_weight=self.config.visual_weight,
                min_similarity=self.config.min_similarity,
            )
            self._retriever = DualPathRetriever(
                self.vector_store,
                self.embedding_model,
                baseline_config,
            )
        else:
            # Note

            if self.vlm_client is None:
                print("[Warning] HAA-RAG requires VLM client, falling back to Baseline")
                self.config.retriever_type = RetrieverType.BASELINE
                self._init_retriever()
                return
            
            self._retriever = HierarchicalAffordanceAwareRAG(
                vector_store=self.vector_store,
                embedding_model=self.embedding_model,
                vlm_client=self.vlm_client,
            )
    
    def retrieve(
        self,
        query_image: Image.Image,
        query_text: str,
        top_k: Optional[int] = None,
        target_affordance: Optional[AffordanceInfo] = None,
    ) -> List[UnifiedRetrievalResult]:
        """retrieve function."""
        top_k = top_k or self.config.top_k
        
        if self.config.retriever_type == RetrieverType.BASELINE:
            return self._retrieve_baseline(query_image, query_text, top_k)
        else:
            return self._retrieve_haa_rag(query_image, query_text, top_k, target_affordance)
    
    def _retrieve_baseline(
        self,
        query_image: Image.Image,
        query_text: str,
        top_k: int,
    ) -> List[UnifiedRetrievalResult]:
        """_retrieve_baseline function."""
        results = self._retriever.retrieve(query_image, query_text, top_k)
        
        return [
            UnifiedRetrievalResult(
                experience_id=r.experience_id,
                object_name=r.object_name,
                category=r.metadata.get("category", "unknown"),
                description=r.object_description,
                grasp_pose=r.grasp_pose,
                combined_score=r.combined_score,
                semantic_score=r.semantic_score,
                visual_score=r.visual_score,
                metadata=r.metadata,
            )
            for r in results
        ]
    
    def _retrieve_haa_rag(
        self,
        query_image: Image.Image,
        query_text: str,
        top_k: int,
        target_affordance: Optional[AffordanceInfo] = None,
    ) -> List[UnifiedRetrievalResult]:
        """_retrieve_haa_rag function."""
        context = self._retriever.retrieve_and_build_context(
            query_image=query_image,
            query_text=query_text,
            top_k=top_k,
            target_affordance=target_affordance,
        )
        
        # Note

        results = []
        for exp in context.get("experiences", []):
            results.append(
                UnifiedRetrievalResult(
                    experience_id=exp.get("id", ""),
                    object_name=exp.get("object_name", ""),
                    category=exp.get("category", ""),
                    description=exp.get("description", ""),
                    grasp_pose=exp.get("grasp_pose", {}),
                    combined_score=exp.get("final_score", 0.0),
                    affordance_score=exp.get("affordance_score"),
                    affordance_type=exp.get("affordance_type"),
                    detail_level=exp.get("detail_level", "full"),
                    semantic_score=exp.get("category_score", 0.0),
                    visual_score=exp.get("visual_score", 0.0),
                    metadata=exp.get("metadata", {}),
                )
            )
        
        return results
    
    def predict_affordance(
        self,
        image: Image.Image,
        object_description: str,
    ) -> Optional[AffordanceInfo]:
        """predict_affordance function."""
        if self.config.retriever_type != RetrieverType.HAA_RAG:
            return None
        
        return self._retriever.predict_affordance(image, object_description)
    
    def add_experience(
        self,
        experience: Dict[str, Any],
        success: bool = True,
    ):
        """add_experience function."""
        if self.config.retriever_type == RetrieverType.HAA_RAG:
            # Note

            if "image" in experience and "affordance" not in experience:
                affordance = self.predict_affordance(
                    experience["image"],
                    experience.get("description", ""),
                )
                if affordance:
                    experience["affordance"] = affordance.__dict__
        
        # Note

        self.vector_store.add(experience)
        
        # Note

        if not success and hasattr(self._retriever, "record_failure"):
            self._retriever.record_failure(experience.get("id"))
    
    def get_retriever_type(self) -> str:
    
        """get_retriever_type function."""
        return self.config.retriever_type.value
    
    def switch_retriever(self, retriever_type: Union[str, RetrieverType]):
    
        """switch_retriever function."""
        if isinstance(retriever_type, str):
            retriever_type = RetrieverType(retriever_type)
        
        self.config.retriever_type = retriever_type
        self._init_retriever()
        print(f"[UnifiedRetriever] Active retriever: {retriever_type.value}")


def create_retriever(
    vector_store,
    embedding_model,
    vlm_client=None,
    use_haa_rag: bool = True,
    **kwargs,
) -> UnifiedRetriever:
    """create_retriever function."""
    config = UnifiedRetrievalConfig(
        retriever_type=RetrieverType.HAA_RAG if use_haa_rag else RetrieverType.BASELINE,
        **kwargs,
    )
    
    return UnifiedRetriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
        vlm_client=vlm_client,
        config=config,
    )
