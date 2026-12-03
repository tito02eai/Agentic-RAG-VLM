"""Core module implementation."""

import os
import sys
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any
import numpy as np
from PIL import Image, ImageDraw

# Note

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_base.schema import GraspExperience, GraspPose, ObjectInfo, Position3D, Quaternion
from knowledge_base.vector_store import ChromaVectorStore, VectorStoreConfig
from core.embedding import EmbeddingModel


def create_sample_dataset() -> List[Dict[str, Any]]:


    """create_sample_dataset function."""
    samples = [
        # Note

        {
            "object_name": "red ceramic mug",
            "category": "cup",
            "description": "Standard ceramic mug with handle",
            "grasp_pose": {
                "position": {"x": 0.35, "y": 0.10, "z": 0.12},
                "orientation": {"qx": 0.0, "qy": 0.707, "qz": 0.0, "qw": 0.707},
                "gripper_width": 0.04,
            },
            "key_insight": "Standard grasp approach",
            "color": "red",
        },
        {
            "object_name": "large coffee cup",
            "category": "cup",
            "description": "Large white coffee cup, wide mouth",
            "grasp_pose": {
                "position": {"x": 0.30, "y": -0.05, "z": 0.08},
                "orientation": {"qx": 0.0, "qy": 0.707, "qz": 0.0, "qw": 0.707},
                "gripper_width": 0.07,
            },
            "key_insight": "Optimal grasp strategy",
            "color": "white",
        },
        {
            "object_name": "glass water cup",
            "category": "cup",
            "description": "Transparent glass cup, fragile",
            "grasp_pose": {
                "position": {"x": 0.32, "y": 0.00, "z": 0.10},
                "orientation": {"qx": 0.0, "qy": 0.707, "qz": 0.0, "qw": 0.707},
                "gripper_width": 0.065,
            },
            "key_insight": "Fragile glass, use gentle grip",
            "color": "transparent",
        },
        
        # Note

        {
            "object_name": "screwdriver",
            "category": "tool",
            "description": "Phillips head screwdriver with rubber grip",
            "grasp_pose": {
                "position": {"x": 0.28, "y": 0.15, "z": 0.05},
                "orientation": {"qx": 0.0, "qy": 0.0, "qz": 0.707, "qw": 0.707},
                "gripper_width": 0.03,
            },
            "key_insight": "Grasp the handle firmly",
            "color": "red",
        },
        {
            "object_name": "adjustable wrench",
            "category": "tool",
            "description": "8-inch adjustable wrench",
            "grasp_pose": {
                "position": {"x": 0.25, "y": -0.10, "z": 0.04},
                "orientation": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
                "gripper_width": 0.04,
            },
            "key_insight": "Grip the handle, avoid the jaw",
            "color": "blue",
        },
        {
            "object_name": "needle-nose pliers",
            "category": "tool",
            "description": "Needle-nose pliers with insulated handle",
            "grasp_pose": {
                "position": {"x": 0.30, "y": 0.05, "z": 0.03},
                "orientation": {"qx": 0.0, "qy": 0.0, "qz": 0.707, "qw": 0.707},
                "gripper_width": 0.025,
            },
            "key_insight": "Firm grip on handle section",
            "color": "silver",
        },
        
        # Note

        {
            "object_name": "water bottle",
            "category": "container",
            "description": "500ml plastic water bottle",
            "grasp_pose": {
                "position": {"x": 0.35, "y": -0.08, "z": 0.12},
                "orientation": {"qx": 0.0, "qy": 0.707, "qz": 0.0, "qw": 0.707},
                "gripper_width": 0.06,
            },
            "key_insight": "Adapted grasp with special handling",
            "color": "transparent",
        },
        {
            "object_name": "metal thermos",
            "category": "container",
            "description": "Stainless steel thermos with lid",
            "grasp_pose": {
                "position": {"x": 0.28, "y": 0.12, "z": 0.06},
                "orientation": {"qx": 0.0, "qy": 0.707, "qz": 0.0, "qw": 0.707},
                "gripper_width": 0.065,
            },
            "key_insight": "Heavy container, firm wrap grip",
            "color": "silver",
        },
        
        # Note

        {
            "object_name": "apple",
            "category": "food",
            "description": "Red apple, round and smooth",
            "grasp_pose": {
                "position": {"x": 0.32, "y": 0.00, "z": 0.04},
                "orientation": {"qx": 0.0, "qy": 0.707, "qz": 0.0, "qw": 0.707},
                "gripper_width": 0.08,
            },
            "key_insight": "Adjusted force for delicate object",
            "color": "red",
        },
        {
            "object_name": "banana",
            "category": "food",
            "description": "Yellow banana, curved shape",
            "grasp_pose": {
                "position": {"x": 0.30, "y": -0.05, "z": 0.03},
                "orientation": {"qx": 0.0, "qy": 0.0, "qz": 0.707, "qw": 0.707},
                "gripper_width": 0.05,
            },
            "key_insight": "Adapted grasp with special handling",
            "color": "yellow",
        },
        
        # Note

        {
            "object_name": "smartphone",
            "category": "electronics",
            "description": "Flat smartphone with glass screen",
            "grasp_pose": {
                "position": {"x": 0.28, "y": 0.08, "z": 0.01},
                "orientation": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
                "gripper_width": 0.075,
            },
            "key_insight": "Adapted grasp with special handling",
            "color": "black",
        },
        {
            "object_name": "wireless mouse",
            "category": "electronics",
            "description": "Ergonomic wireless mouse",
            "grasp_pose": {
                "position": {"x": 0.25, "y": -0.10, "z": 0.02},
                "orientation": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
                "gripper_width": 0.05,
            },
            "key_insight": "Optimal grasp strategy",
            "color": "black",
        },
    ]
    
    return samples


def generate_sample_image(
    object_name: str,
    color: str,
    category: str,
    size: tuple = (640, 480),
) -> Image.Image:
    """generate_sample_image function."""
    # Note

    color_map = {
        "red": (255, 100, 100),
        "blue": (100, 100, 255),
        "green": (100, 255, 100),
        "yellow": (255, 255, 100),
        "white": (240, 240, 240),
        "black": (50, 50, 50),
        "silver": (192, 192, 192),
        "transparent": (200, 230, 255),
    }
    
    # Note

    shape_map = {
        "cup": "ellipse",
        "tool": "rectangle",
        "container": "rectangle",
        "food": "ellipse",
        "electronics": "rectangle",
    }
    
    # Note

    img = Image.new("RGB", size, (245, 245, 245))
    draw = ImageDraw.Draw(img)
    
    # Note

    draw.rectangle([0, size[1]//2, size[0], size[1]], fill=(200, 180, 160))
    
    # Note

    obj_color = color_map.get(color, (128, 128, 128))
    cx, cy = size[0] // 2, size[1] // 2
    
    shape = shape_map.get(category, "rectangle")
    if shape == "ellipse":
        draw.ellipse([cx-50, cy-50, cx+50, cy+50], fill=obj_color, outline=(0, 0, 0))
    else:
        draw.rectangle([cx-60, cy-40, cx+60, cy+40], fill=obj_color, outline=(0, 0, 0))
        
    # Note

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 20)
    except:
        font = None
    draw.text((10, 10), object_name, fill=(0, 0, 0), font=font)
    
    return img


def build_knowledge_base(
    output_dir: str = "./data",
    collection_name: str = "grasp_experiences",
    generate_images: bool = True,
) -> None:
    """build_knowledge_base function."""
    print("="*60)
    print("Building grasp experience knowledge base")
    print("="*60)
    
    # Note

    db_dir = os.path.join(output_dir, "chroma_db")
    image_dir = os.path.join(output_dir, "grasp_images")
    os.makedirs(db_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    
    # Note

    vector_store = ChromaVectorStore(VectorStoreConfig(
        persist_directory=db_dir,
        collection_name=collection_name,
    ))
    vector_store.initialize()
    
    # Note

    print("\n[INFO] load...")
    embedding_model = EmbeddingModel()
    
    # Note

    samples = create_sample_dataset()
    print(f"\n[INFO] Processing {len(samples)} experiences")
    
    # Note

    for i, sample in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] Adding: {sample['object_name']}")
        
        # Note

        exp_id = f"exp_{datetime.now().strftime('%Y%m%d')}_{i:04d}"
        
        # Note

        if generate_images:
            image = generate_sample_image(
                sample["object_name"],
                sample.get("color", "gray"),
                sample["category"],
            )
            image_path = os.path.join(image_dir, f"{exp_id}.jpg")
            image.save(image_path)
        else:
            image_path = ""
            image = Image.new("RGB", (640, 480), (128, 128, 128))
            
        # Note

        text_desc = f"{sample['category']} {sample['object_name']} {sample['description']}"
        text_embedding = embedding_model.encode_text(text_desc)[0]
        visual_embedding = embedding_model.encode_image(image)[0]
        
        # Note

        metadata = {
            "object_name": sample["object_name"],
            "category": sample["category"],
            "description": sample["description"],
            "image_path": image_path,
            "grasp_pose": sample["grasp_pose"],
            "key_insight": sample.get("key_insight", ""),
            "success": True,
            "confidence": 0.95,
            "visual_embedding": visual_embedding.tolist(),
            "timestamp": datetime.now().isoformat(),
        }
        
        # Note

        vector_store.add(
            ids=[exp_id],
            embeddings=text_embedding.reshape(1, -1),
            metadatas=[metadata],
            documents=[text_desc],
        )
        
    # Note

    count = vector_store.count()
    print(f"\n{'='*60}")
    print(f"Knowledge base build complete!")
    print(f"- Database path: {db_dir}")
    print(f"- Image path: {image_dir}")
    print(f"- Total entries: {count}")
    print(f"{'='*60}")


def import_from_json(json_path: str, output_dir: str = "./data") -> None:


    """import_from_json function."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    print(f"[INFO] Imported from {json_path}, {len(data)} experiences")
    
    # Note

    # ...
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build grasp experience knowledge base")
    parser.add_argument("--output-dir", type=str, default="./data", help="Output directory")
    parser.add_argument("--collection", type=str, default="grasp_experiences", help="Collection name")
    parser.add_argument("--no-images", action="store_true", help="Skip image generation")
    parser.add_argument("--from-json", type=str, help="JSON file path")
    
    args = parser.parse_args()
    
    if args.from_json:
        import_from_json(args.from_json, args.output_dir)
    else:
        build_knowledge_base(
            output_dir=args.output_dir,
            collection_name=args.collection,
            generate_images=not args.no_images,
        )
