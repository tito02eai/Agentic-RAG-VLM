"""Core module implementation."""

import os
from typing import List, Union, Optional
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image


@dataclass
class VisionEncoderConfig:
    """VisionEncoderConfig class."""
    model_name: str = "ViT-L-14"
    pretrained: str = "openai"
    device: str = "cuda"
    batch_size: int = 32


@dataclass
class TextEncoderConfig:
    """TextEncoderConfig class."""
    model_name: str = "BAAI/bge-large-zh-v1.5"
    device: str = "cuda"
    batch_size: int = 64


class VisionEncoder:


    """VisionEncoder class."""
    def __init__(self, config: Optional[VisionEncoderConfig] = None):
        self.config = config or VisionEncoderConfig()
        self.model = None
        self.preprocess = None
        self._initialized = False
        
    def initialize(self) -> None:
        
        """initialize function."""
        if self._initialized:
            return
            
        try:
            import open_clip
            
            print(f"[VisionEncoder] load: {self.config.model_name}")
            
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.config.model_name,
                pretrained=self.config.pretrained,
            )
            self.model = self.model.to(self.config.device)
            self.model.eval()
            
            print(f"[VisionEncoder] Model loaded successfully")
            self._initialized = True
            
        except ImportError:
            raise ImportError("open_clip_torch is required: pip install open_clip_torch")
            
    def encode(
        self,
        images: Union[Image.Image, List[Image.Image], str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """encode function."""
        if not self._initialized:
            self.initialize()
            
        # Note

        if not isinstance(images, list):
            images = [images]
            
        # Note

        pil_images = []
        for img in images:
            if isinstance(img, str):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img.convert("RGB"))
                
        # Note

        image_tensors = torch.stack([
            self.preprocess(img) for img in pil_images
        ]).to(self.config.device)
        
        # Note

        with torch.no_grad():
            features = self.model.encode_image(image_tensors)
            
            if normalize:
                features = features / features.norm(dim=-1, keepdim=True)
                
        return features.cpu().numpy()
        
    @property
    def embedding_dim(self) -> int:
        """embedding_dim function."""
        if not self._initialized:
            self.initialize()
        # Note

        return 768


class TextEncoder:


    """TextEncoder class."""
    def __init__(self, config: Optional[TextEncoderConfig] = None):
        self.config = config or TextEncoderConfig()
        self.model = None
        self._initialized = False
        
    def initialize(self) -> None:
        
        """initialize function."""
        if self._initialized:
            return
            
        try:
            from sentence_transformers import SentenceTransformer
            
            print(f"[TextEncoder] load: {self.config.model_name}")
            
            self.model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
            )
            
            print(f"[TextEncoder] Model loaded successfully")
            self._initialized = True
            
        except ImportError:
            raise ImportError("sentence-transformers is required: pip install sentence-transformers")
            
    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """encode function."""
        if not self._initialized:
            self.initialize()
            
        # Note

        if isinstance(texts, str):
            texts = [texts]
            
        # Note

        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        
        return embeddings
        
    @property
    def embedding_dim(self) -> int:
        """embedding_dim function."""
        if not self._initialized:
            self.initialize()
        return self.model.get_sentence_embedding_dimension()


class EmbeddingModel:


    """EmbeddingModel class."""
    def __init__(
        self,
        vision_config: Optional[VisionEncoderConfig] = None,
        text_config: Optional[TextEncoderConfig] = None,
    ):
        self.vision_encoder = VisionEncoder(vision_config)
        self.text_encoder = TextEncoder(text_config)
        
    def encode_image(
        self,
        images: Union[Image.Image, List[Image.Image], str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """encode_image function."""
        return self.vision_encoder.encode(images, normalize)
        
    def encode_text(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
    ) -> np.ndarray:
        """encode_text function."""
        return self.text_encoder.encode(texts, normalize)
        
    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
    ) -> np.ndarray:
        """compute_similarity function."""
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        # Note

        similarity = np.dot(candidate_embeddings, query_embedding.T).squeeze()
        return similarity


# Note

_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model(
    vision_config: Optional[VisionEncoderConfig] = None,
    text_config: Optional[TextEncoderConfig] = None,
) -> EmbeddingModel:
    """get_embedding_model function."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel(vision_config, text_config)
    return _embedding_model
