"""Core module implementation."""

import json
import time
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
from PIL import Image
from pathlib import Path


class ModalityType(Enum):


    """ModalityType class."""
    TEXT = "text"
    IMAGE = "image"
    DEPTH = "depth"
    POINTCLOUD = "pointcloud"


class FusionStrategy(Enum):


    """FusionStrategy class."""
    EARLY = "early"           # Note
    LATE = "late"             # Note
    ADAPTIVE = "adaptive"     # Note


@dataclass
class ModalityWeight:
    """ModalityWeight class."""
    text: float = 0.35
    image: float = 0.40
    geometry: float = 0.25    # Note
    
    def normalize(self):
    
        """normalize function."""
        total = self.text + self.image + self.geometry
        return ModalityWeight(
            text=self.text / total,
            image=self.image / total,
            geometry=self.geometry / total,
        )


@dataclass
class MultiModalQuery:
    """MultiModalQuery class."""
    text: Optional[str] = None
    image: Optional[Image.Image] = None
    depth: Optional[np.ndarray] = None          # Note
    pointcloud: Optional[np.ndarray] = None     # Note
    
    # Note

    object_name: Optional[str] = None
    task_type: Optional[str] = None             # "grasp", "place", "handover"


@dataclass
class MultiModalExperience:
    """MultiModalExperience class."""
    id: str
    object_name: str
    category: str
    
    # Note

    text_description: str
    image_path: Optional[str] = None
    depth_path: Optional[str] = None
    pointcloud_path: Optional[str] = None
    
    # Note

    text_embedding: Optional[np.ndarray] = None
    image_embedding: Optional[np.ndarray] = None
    geometry_embedding: Optional[np.ndarray] = None
    
    # Note

    grasp_pose: Dict[str, Any] = field(default_factory=dict)
    affordance: Dict[str, Any] = field(default_factory=dict)
    key_insight: str = ""
    
    # Note

    dimensions: Optional[Dict[str, float]] = None  # width, height, depth
    shape_descriptor: Optional[str] = None         # "cylindrical", "box", "spherical"


@dataclass
class MultiModalRetrievalResult:
    """MultiModalRetrievalResult class."""
    experience: MultiModalExperience
    
    # Note

    text_score: float = 0.0
    image_score: float = 0.0
    geometry_score: float = 0.0
    
    # Note

    fused_score: float = 0.0
    
    # Note

    affordance_score: float = 0.0


class TextEncoder:


    """TextEncoder class."""
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self.model = None
        self.dimension = 1024  # Note
        
    def load(self):
        
        """load function."""
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.model_name)
            except ImportError:
                print("[TextEncoder] sentence-transformers not installed, using mock")
                self.model = "mock"
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
    
        """encode function."""
        self.load()
        
        if isinstance(texts, str):
            texts = [texts]
        
        if self.model == "mock":
            # Note

            return np.random.randn(len(texts), self.dimension).astype(np.float32)
        
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings


class ImageEncoder:


    """ImageEncoder class."""
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.dimension = 512  # Note
        
    def load(self):
        
        """load function."""
        if self.model is None:
            try:
                from transformers import CLIPModel, CLIPProcessor
                self.model = CLIPModel.from_pretrained(self.model_name)
                self.processor = CLIPProcessor.from_pretrained(self.model_name)
            except Exception:
                print("[ImageEncoder] CLIP not available, using mock")
                self.model = "mock"
    
    def encode(self, images: Union[Image.Image, List[Image.Image]]) -> np.ndarray:
    
        """encode function."""
        self.load()
        
        if isinstance(images, Image.Image):
            images = [images]
        
        if self.model == "mock":
            return np.random.randn(len(images), self.dimension).astype(np.float32)
        
        inputs = self.processor(images=images, return_tensors="pt")
        outputs = self.model.get_image_features(**inputs)
        embeddings = outputs.detach().numpy()
        # Note

        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings


class GeometryEncoder:


    """GeometryEncoder class."""
    def __init__(self, encoder_type: str = "depth"):
        self.encoder_type = encoder_type
        self.dimension = 256  # Note
        
    def encode_depth(self, depth: np.ndarray) -> np.ndarray:
        
        """encode_depth function."""
        if depth is None:
            return np.zeros(self.dimension, dtype=np.float32)
        
        # Note

        features = []
        
        # Note

        features.extend([
            np.mean(depth),
            np.std(depth),
            np.min(depth),
            np.max(depth),
            np.median(depth),
        ])
        
        # Note

        grad_x = np.gradient(depth, axis=1)
        grad_y = np.gradient(depth, axis=0)
        features.extend([
            np.mean(np.abs(grad_x)),
            np.mean(np.abs(grad_y)),
            np.std(grad_x),
            np.std(grad_y),
        ])
        
        # Note

        h, w = depth.shape[:2]
        for i in range(3):
            for j in range(3):
                region = depth[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3]
                features.extend([np.mean(region), np.std(region)])
        
        # Note

        features = np.array(features, dtype=np.float32)
        if len(features) < self.dimension:
            features = np.pad(features, (0, self.dimension - len(features)))
        else:
            features = features[:self.dimension]
        
        # Note

        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        return features
    
    def encode_pointcloud(self, points: np.ndarray) -> np.ndarray:
    
        """encode_pointcloud function."""
        if points is None or len(points) == 0:
            return np.zeros(self.dimension, dtype=np.float32)
        
        features = []
        
        # Note

        centroid = np.mean(points, axis=0)
        centered = points - centroid
        
        # Note

        features.extend(centroid.tolist())
        features.extend([
            np.std(centered[:, 0]),
            np.std(centered[:, 1]),
            np.std(centered[:, 2]),
        ])
        
        # Note

        bbox_min = np.min(points, axis=0)
        bbox_max = np.max(points, axis=0)
        bbox_size = bbox_max - bbox_min
        features.extend(bbox_size.tolist())
        
        # Note

        try:
            cov = np.cov(centered.T)
            eigenvalues, eigenvectors = np.linalg.eig(cov)
            # Note

            idx = np.argsort(eigenvalues)[::-1]
            features.extend(eigenvalues[idx].tolist())
            features.extend(eigenvectors[:, idx[0]].tolist())  # Note
        except:
            features.extend([0] * 6)
        
        # Padding
        features = np.array(features, dtype=np.float32)
        if len(features) < self.dimension:
            features = np.pad(features, (0, self.dimension - len(features)))
        else:
            features = features[:self.dimension]
        
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        
        return features
    
    def encode(self, data: Union[np.ndarray, None], data_type: str = "depth") -> np.ndarray:
    
        """encode function."""
        if data_type == "depth":
            return self.encode_depth(data)
        else:
            return self.encode_pointcloud(data)


class AdaptiveWeightPredictor:


    """AdaptiveWeightPredictor class."""
    def __init__(self, vlm_client = None):
        self.vlm_client = vlm_client
        self.default_weights = ModalityWeight()
    
    def predict_weights(self, query: MultiModalQuery) -> ModalityWeight:
    
        """predict_weights function."""
        weights = ModalityWeight(text=0.35, image=0.40, geometry=0.25)
        
        if query.text:
            text_lower = query.text.lower()
            
            # Note

            geometry_keywords = ["shape", "cylinder", "sphere", "cube", "width", "length", 
                               "round", "square", "size", "height", "width", "dimension"]
            # Note

            visual_keywords = ["appearance", "surface", "shiny", "matte", "color", "pattern",
                             "red", "blue", "green", "transparent", "color", "texture"]
            # Note

            function_keywords = ["grasp", "hold", "pour", "cut", "stack",
                               "handle", "container", "tool", "fragile", "liquid"]
            
            geometry_score = sum(1 for kw in geometry_keywords if kw in text_lower)
            visual_score = sum(1 for kw in visual_keywords if kw in text_lower)
            function_score = sum(1 for kw in function_keywords if kw in text_lower)
            
            total_score = max(1, geometry_score + visual_score + function_score)
            
            if geometry_score > 0:
                weights.geometry += 0.15 * (geometry_score / total_score)
            if visual_score > 0:
                weights.image += 0.15 * (visual_score / total_score)
            if function_score > 0:
                weights.text += 0.15 * (function_score / total_score)
        
        # Note

        if query.image is None:
            weights.image *= 0.3
        if query.depth is None and query.pointcloud is None:
            weights.geometry *= 0.3
        
        return weights.normalize()


class MultiModalVectorStore:


    """MultiModalVectorStore class."""
    def __init__(self, persist_dir: str = "./data/multimodal_store"):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Note

        self.experiences: Dict[str, MultiModalExperience] = {}
        
        # Note

        self.text_embeddings: Dict[str, np.ndarray] = {}
        self.image_embeddings: Dict[str, np.ndarray] = {}
        self.geometry_embeddings: Dict[str, np.ndarray] = {}
    
    def add(self, experience: MultiModalExperience):
    
        """add function."""
        self.experiences[experience.id] = experience
        
        if experience.text_embedding is not None:
            self.text_embeddings[experience.id] = experience.text_embedding
        if experience.image_embedding is not None:
            self.image_embeddings[experience.id] = experience.image_embedding
        if experience.geometry_embedding is not None:
            self.geometry_embeddings[experience.id] = experience.geometry_embedding
    
    def search_text(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
    
        """search_text function."""
        if not self.text_embeddings:
            return []
        
        scores = []
        for exp_id, emb in self.text_embeddings.items():
            score = np.dot(query_embedding.flatten(), emb.flatten())
            scores.append((exp_id, float(score)))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def search_image(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
    
        """search_image function."""
        if not self.image_embeddings:
            return []
        
        scores = []
        for exp_id, emb in self.image_embeddings.items():
            score = np.dot(query_embedding.flatten(), emb.flatten())
            scores.append((exp_id, float(score)))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def search_geometry(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
    
        """search_geometry function."""
        if not self.geometry_embeddings:
            return []
        
        scores = []
        for exp_id, emb in self.geometry_embeddings.items():
            score = np.dot(query_embedding.flatten(), emb.flatten())
            scores.append((exp_id, float(score)))
        
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class MultiModalRetriever:


    """MultiModalRetriever class."""
    def __init__(
        self,
        vector_store: Optional[MultiModalVectorStore] = None,
        text_encoder: Optional[TextEncoder] = None,
        image_encoder: Optional[ImageEncoder] = None,
        geometry_encoder: Optional[GeometryEncoder] = None,
        fusion_strategy: FusionStrategy = FusionStrategy.LATE,
    ):
        self.vector_store = vector_store or MultiModalVectorStore()
        self.text_encoder = text_encoder or TextEncoder()
        self.image_encoder = image_encoder or ImageEncoder()
        self.geometry_encoder = geometry_encoder or GeometryEncoder()
        self.fusion_strategy = fusion_strategy
        self.weight_predictor = AdaptiveWeightPredictor()
    
    def encode_query(self, query: MultiModalQuery) -> Dict[str, np.ndarray]:
    
        """encode_query function."""
        embeddings = {}
        
        if query.text:
            embeddings["text"] = self.text_encoder.encode(query.text)
        
        if query.image is not None:
            embeddings["image"] = self.image_encoder.encode(query.image)
        
        if query.depth is not None:
            embeddings["geometry"] = self.geometry_encoder.encode(query.depth, "depth")
        elif query.pointcloud is not None:
            embeddings["geometry"] = self.geometry_encoder.encode(query.pointcloud, "pointcloud")
        
        return embeddings
    
    def retrieve(
        self,
        query: MultiModalQuery,
        top_k: int = 5,
        weights: Optional[ModalityWeight] = None,
    ) -> List[MultiModalRetrievalResult]:
        """retrieve function."""
        start_time = time.time()
        
        # Note

        query_embeddings = self.encode_query(query)
        
        # Note

        if weights is None:
            weights = self.weight_predictor.predict_weights(query)
        
        # Note

        text_results = {}
        image_results = {}
        geometry_results = {}
        
        if "text" in query_embeddings:
            for exp_id, score in self.vector_store.search_text(query_embeddings["text"], top_k * 3):
                text_results[exp_id] = score
        
        if "image" in query_embeddings:
            for exp_id, score in self.vector_store.search_image(query_embeddings["image"], top_k * 3):
                image_results[exp_id] = score
        
        if "geometry" in query_embeddings:
            for exp_id, score in self.vector_store.search_geometry(query_embeddings["geometry"], top_k * 3):
                geometry_results[exp_id] = score
        
        # Note

        all_exp_ids = set(text_results.keys()) | set(image_results.keys()) | set(geometry_results.keys())
        
        results = []
        for exp_id in all_exp_ids:
            experience = self.vector_store.experiences.get(exp_id)
            if experience is None:
                continue
            
            text_score = text_results.get(exp_id, 0)
            image_score = image_results.get(exp_id, 0)
            geometry_score = geometry_results.get(exp_id, 0)
            
            # Note

            fused_score = (
                weights.text * text_score +
                weights.image * image_score +
                weights.geometry * geometry_score
            )
            
            results.append(MultiModalRetrievalResult(
                experience=experience,
                text_score=text_score,
                image_score=image_score,
                geometry_score=geometry_score,
                fused_score=fused_score,
            ))
        
        # Note

        results.sort(key=lambda x: x.fused_score, reverse=True)
        
        elapsed = (time.time() - start_time) * 1000
        print(f"[MultiModalRetriever] Retrieval complete: {len(results)} results, {elapsed:.1f}ms")
        
        return results[:top_k]
    
    def retrieve_cross_modal(
        self,
        query: MultiModalQuery,
        source_modality: ModalityType,
        target_modality: ModalityType,
        top_k: int = 5,
    ) -> List[MultiModalRetrievalResult]:
        """retrieve_cross_modal function."""
        query_embeddings = self.encode_query(query)
        
        source_key = source_modality.value
        if source_key not in query_embeddings:
            print(f"[CrossModal] Cross-modal query: {source_modality} matching")
            return []
        
        # Note

        if target_modality == ModalityType.TEXT:
            search_results = self.vector_store.search_text(query_embeddings[source_key], top_k)
        elif target_modality == ModalityType.IMAGE:
            search_results = self.vector_store.search_image(query_embeddings[source_key], top_k)
        else:
            search_results = self.vector_store.search_geometry(query_embeddings[source_key], top_k)
        
        results = []
        for exp_id, score in search_results:
            experience = self.vector_store.experiences.get(exp_id)
            if experience:
                results.append(MultiModalRetrievalResult(
                    experience=experience,
                    fused_score=score,
                ))
        
        return results


class MultiModalRAG:


    """MultiModalRAG class."""
    def __init__(
        self,
        retriever: MultiModalRetriever,
        affordance_predictor=None,  # Note
        vlm_client=None,
    ):
        self.retriever = retriever
        self.affordance_predictor = affordance_predictor
        self.vlm_client = vlm_client
    
    def retrieve_and_build_context(
        self,
        query_image: Image.Image,
        query_text: str,
        query_depth: Optional[np.ndarray] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """retrieve_and_build_context function."""
        # Note

        query = MultiModalQuery(
            text=query_text,
            image=query_image,
            depth=query_depth,
        )
        
        # Note

        results = self.retriever.retrieve(query, top_k)
        
        # Note

        if self.affordance_predictor and query_image:
            target_affordance = self.affordance_predictor.predict(query_image, query_text)
            for result in results:
                exp_aff = result.experience.affordance
                if exp_aff and target_affordance:
                    # Note

                    if exp_aff.get("primary") == target_affordance.get("primary"):
                        result.affordance_score = 0.8
                    else:
                        result.affordance_score = 0.3
        
        # Note

        context = {
            "query_text": query_text,
            "experiences": [],
            "modality_weights": None,
        }
        
        for result in results:
            exp = result.experience
            context["experiences"].append({
                "id": exp.id,
                "object_name": exp.object_name,
                "category": exp.category,
                "description": exp.text_description,
                "grasp_pose": exp.grasp_pose,
                "affordance": exp.affordance,
                "key_insight": exp.key_insight,
                "scores": {
                    "text": result.text_score,
                    "image": result.image_score,
                    "geometry": result.geometry_score,
                    "fused": result.fused_score,
                    "affordance": result.affordance_score,
                },
            })
        
        return context


# Note

def create_multimodal_rag(
    persist_dir: str = "./data/multimodal_store",
    vlm_client=None,
) -> MultiModalRAG:
    """create_multimodal_rag function."""
    vector_store = MultiModalVectorStore(persist_dir)
    retriever = MultiModalRetriever(vector_store)
    return MultiModalRAG(retriever, vlm_client=vlm_client)
