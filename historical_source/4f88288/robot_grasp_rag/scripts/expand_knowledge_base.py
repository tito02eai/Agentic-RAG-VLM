"""
扩展知识库到 100+ 条
自动生成多样化的抓取经验数据

数据生成策略:
1. 基础物体模板 (20类)
2. 属性变体 (颜色、尺寸、材质)
3. 抓取姿态变体
4. 场景变体
"""

import os
import sys
import json
import random
import argparse
from datetime import datetime
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_base.vector_store import ChromaVectorStore, VectorStoreConfig
from core.embedding import EmbeddingModel


# ============================================================================
# 数据模板定义
# ============================================================================

# 物体类别及其基础属性
OBJECT_TEMPLATES = {
    "cup": {
        "base_names": ["马克杯", "咖啡杯", "水杯", "茶杯", "保温杯"],
        "materials": ["陶瓷", "玻璃", "塑料", "不锈钢", "纸质"],
        "sizes": ["小号", "中号", "大号"],
        "features": ["带把手", "无把手", "双层", "带盖"],
        "grasp_strategies": [
            {"position": "把手", "insight": "从把手处抓取最稳定", "width": 0.03},
            {"position": "杯身", "insight": "从杯身两侧夹取", "width": 0.07},
            {"position": "杯口", "insight": "从杯口边缘抓取", "width": 0.08},
        ],
        "cautions": ["注意杯内液体", "玻璃易碎需轻拿", "保持水平防倾斜"],
    },
    "bottle": {
        "base_names": ["水瓶", "饮料瓶", "调料瓶", "喷雾瓶", "酒瓶"],
        "materials": ["塑料", "玻璃", "金属", "陶瓷"],
        "sizes": ["250ml", "500ml", "1L", "2L"],
        "features": ["带盖", "喷头", "压嘴", "旋盖"],
        "grasp_strategies": [
            {"position": "瓶身中部", "insight": "从瓶身中部抓取最稳定", "width": 0.06},
            {"position": "瓶颈", "insight": "从瓶颈处抓取便于倾倒", "width": 0.03},
            {"position": "瓶底", "insight": "托住瓶底更安全", "width": 0.07},
        ],
        "cautions": ["注意瓶内液体重量", "玻璃瓶需小心", "避免挤压变形"],
    },
    "tool": {
        "base_names": ["螺丝刀", "扳手", "钳子", "锤子", "剪刀", "刀具", "尺子"],
        "materials": ["金属", "塑料手柄", "橡胶手柄", "木质手柄"],
        "sizes": ["小型", "中型", "大型"],
        "features": ["十字头", "一字头", "活动式", "固定式"],
        "grasp_strategies": [
            {"position": "手柄", "insight": "抓取手柄部分最安全", "width": 0.03},
            {"position": "工具中部", "insight": "从中部抓取便于递送", "width": 0.04},
        ],
        "cautions": ["注意尖锐部分", "避免触碰刀刃", "递送时刀尖朝自己"],
    },
    "fruit": {
        "base_names": ["苹果", "橙子", "香蕉", "梨", "桃子", "李子", "猕猴桃", "柠檬"],
        "materials": [],  # 水果无材质
        "sizes": ["小", "中", "大"],
        "features": ["成熟", "未熟", "有叶子", "带枝"],
        "grasp_strategies": [
            {"position": "果身", "insight": "轻柔抓取整个果身", "width": 0.06},
            {"position": "果柄", "insight": "从果柄处捏取", "width": 0.02},
        ],
        "cautions": ["避免压坏果肉", "成熟水果更脆弱", "轻拿轻放"],
    },
    "vegetable": {
        "base_names": ["番茄", "黄瓜", "胡萝卜", "土豆", "洋葱", "青椒", "茄子"],
        "materials": [],
        "sizes": ["小", "中", "大"],
        "features": ["新鲜", "带叶", "带泥"],
        "grasp_strategies": [
            {"position": "中部", "insight": "从中部轻柔抓取", "width": 0.05},
            {"position": "根部", "insight": "从根部抓取更稳", "width": 0.03},
        ],
        "cautions": ["避免压坏", "番茄特别脆弱", "注意清洁"],
    },
    "electronics": {
        "base_names": ["手机", "遥控器", "计算器", "充电宝", "鼠标", "U盘", "耳机盒"],
        "materials": ["塑料", "金属", "玻璃屏幕"],
        "sizes": ["小型", "中型", "大型"],
        "features": ["带屏幕", "带按键", "无线", "有线"],
        "grasp_strategies": [
            {"position": "边缘", "insight": "从边缘抓取避免触碰屏幕", "width": 0.01},
            {"position": "侧面", "insight": "从侧面夹取", "width": 0.02},
            {"position": "背面", "insight": "托住背面抓取", "width": 0.08},
        ],
        "cautions": ["避免触碰屏幕", "防止静电", "轻放防摔"],
    },
    "stationery": {
        "base_names": ["笔", "铅笔", "记号笔", "尺子", "橡皮", "订书机", "胶带"],
        "materials": ["塑料", "金属", "木质"],
        "sizes": ["小", "中", "大"],
        "features": ["带帽", "按压式", "旋转式"],
        "grasp_strategies": [
            {"position": "中部", "insight": "从中部抓取", "width": 0.015},
            {"position": "尾端", "insight": "从尾端捏取", "width": 0.01},
        ],
        "cautions": ["细长物品注意方向", "避免墨水泄漏"],
    },
    "container": {
        "base_names": ["盒子", "罐子", "篮子", "碗", "盘子", "托盘"],
        "materials": ["塑料", "金属", "纸质", "竹制", "陶瓷"],
        "sizes": ["小号", "中号", "大号"],
        "features": ["带盖", "无盖", "有提手", "可折叠"],
        "grasp_strategies": [
            {"position": "边缘", "insight": "从边缘抓取", "width": 0.02},
            {"position": "提手", "insight": "从提手抓取", "width": 0.03},
            {"position": "底部", "insight": "托住底部", "width": 0.10},
        ],
        "cautions": ["注意容器内物品", "保持水平", "陶瓷易碎"],
    },
    "food_package": {
        "base_names": ["零食袋", "饼干盒", "罐头", "方便面", "牛奶盒", "酸奶杯"],
        "materials": ["塑料袋", "纸盒", "金属罐", "塑料杯"],
        "sizes": ["小包", "中包", "大包", "家庭装"],
        "features": ["密封", "开封", "带拉环", "撕口"],
        "grasp_strategies": [
            {"position": "中部", "insight": "从中部抓取", "width": 0.05},
            {"position": "顶部", "insight": "从顶部捏取", "width": 0.03},
        ],
        "cautions": ["避免挤压", "注意密封", "易碎品轻拿"],
    },
    "toy": {
        "base_names": ["积木", "玩偶", "小车", "球", "拼图盒", "魔方"],
        "materials": ["塑料", "布料", "木质", "橡胶"],
        "sizes": ["迷你", "小号", "中号", "大号"],
        "features": ["软质", "硬质", "可变形", "有声"],
        "grasp_strategies": [
            {"position": "主体", "insight": "抓取主体部分", "width": 0.05},
            {"position": "边缘", "insight": "从边缘抓取", "width": 0.04},
        ],
        "cautions": ["软质玩具可适当用力", "避免损坏可动部件"],
    },
    "kitchenware": {
        "base_names": ["勺子", "叉子", "筷子", "铲子", "漏勺", "夹子"],
        "materials": ["不锈钢", "塑料", "木质", "硅胶"],
        "sizes": ["小", "中", "大"],
        "features": ["长柄", "短柄", "防滑", "隔热"],
        "grasp_strategies": [
            {"position": "手柄", "insight": "从手柄处抓取", "width": 0.02},
            {"position": "中部", "insight": "从中部抓取便于递送", "width": 0.015},
        ],
        "cautions": ["注意尖锐部分", "热的餐具需等冷却"],
    },
    "cleaning": {
        "base_names": ["抹布", "海绵", "刷子", "拖把", "扫帚", "喷壶"],
        "materials": ["布料", "塑料", "木质", "金属"],
        "sizes": ["小", "中", "大"],
        "features": ["干燥", "潮湿", "带柄", "手持"],
        "grasp_strategies": [
            {"position": "手柄", "insight": "从手柄抓取", "width": 0.03},
            {"position": "主体", "insight": "直接抓取主体", "width": 0.06},
        ],
        "cautions": ["潮湿物品注意防滑", "避免污染其他物品"],
    },
    "book": {
        "base_names": ["书本", "杂志", "笔记本", "文件夹", "信封", "名片"],
        "materials": ["纸质", "塑料封面", "皮质封面"],
        "sizes": ["A5", "A4", "B5", "口袋本"],
        "features": ["精装", "平装", "活页", "线装"],
        "grasp_strategies": [
            {"position": "书脊", "insight": "从书脊处抓取", "width": 0.02},
            {"position": "边缘", "insight": "从边缘夹取", "width": 0.01},
            {"position": "平面", "insight": "平托书本", "width": 0.15},
        ],
        "cautions": ["避免弯折书页", "多本书注意重量"],
    },
    "clothing": {
        "base_names": ["T恤", "毛巾", "袜子", "帽子", "手套", "围巾"],
        "materials": ["棉质", "涤纶", "羊毛", "丝绸"],
        "sizes": ["S", "M", "L", "XL"],
        "features": ["叠放", "卷起", "挂起", "散放"],
        "grasp_strategies": [
            {"position": "中心", "insight": "从中心捏取", "width": 0.04},
            {"position": "边缘", "insight": "从边缘提起", "width": 0.02},
        ],
        "cautions": ["柔软物品需确认抓稳", "避免拉扯变形"],
    },
    "medicine": {
        "base_names": ["药瓶", "药盒", "创可贴", "体温计", "口罩盒"],
        "materials": ["塑料", "纸盒", "玻璃", "金属"],
        "sizes": ["小", "中", "大"],
        "features": ["密封", "开封", "带说明书"],
        "grasp_strategies": [
            {"position": "主体", "insight": "从主体抓取", "width": 0.04},
            {"position": "边缘", "insight": "从边缘夹取", "width": 0.02},
        ],
        "cautions": ["玻璃药瓶易碎", "注意密封保存"],
    },
}

# 颜色列表
COLORS = [
    "红色", "蓝色", "绿色", "黄色", "白色", "黑色", "粉色", "紫色",
    "橙色", "灰色", "棕色", "透明", "银色", "金色", "彩色", "条纹"
]

# 场景列表
SCENES = [
    "桌面", "柜台", "架子", "地面", "抽屉", "冰箱", "微波炉", "洗碗机"
]


@dataclass
class GeneratedExperience:
    """生成的抓取经验"""
    object_name: str
    category: str
    description: str
    color: str
    material: str
    size: str
    features: List[str]
    grasp_position: str
    grasp_insight: str
    gripper_width: float
    caution: str
    scene: str
    pose: Dict[str, float]


def generate_random_pose() -> Dict[str, float]:
    """生成随机抓取姿态"""
    return {
        "position": {
            "x": round(random.uniform(0.2, 0.5), 3),
            "y": round(random.uniform(-0.3, 0.3), 3),
            "z": round(random.uniform(0.02, 0.2), 3),
        },
        "orientation": {
            "qx": round(random.uniform(-0.1, 0.1), 3),
            "qy": round(random.uniform(0.6, 0.8), 3),
            "qz": round(random.uniform(-0.1, 0.1), 3),
            "qw": round(random.uniform(0.6, 0.8), 3),
        },
        "gripper_width": round(random.uniform(0.02, 0.1), 3),
    }


def generate_experience(category: str, template: Dict) -> GeneratedExperience:
    """生成单条抓取经验"""
    base_name = random.choice(template["base_names"])
    color = random.choice(COLORS)
    material = random.choice(template["materials"]) if template["materials"] else ""
    size = random.choice(template["sizes"]) if template["sizes"] else ""
    features = random.sample(template["features"], min(2, len(template["features"])))
    strategy = random.choice(template["grasp_strategies"])
    caution = random.choice(template["cautions"])
    scene = random.choice(SCENES)
    
    # 构建物体名称
    name_parts = []
    if color and color != "透明":
        name_parts.append(color)
    if size:
        name_parts.append(size)
    if material:
        name_parts.append(material)
    name_parts.append(base_name)
    object_name = "".join(name_parts)
    
    # 构建描述
    desc_parts = [object_name]
    if features:
        desc_parts.append("，" + "、".join(features))
    description = "".join(desc_parts)
    
    # 构建抓取建议
    grasp_insight = f"{strategy['insight']}，{caution}"
    
    return GeneratedExperience(
        object_name=object_name,
        category=category,
        description=description,
        color=color,
        material=material,
        size=size,
        features=features,
        grasp_position=strategy["position"],
        grasp_insight=grasp_insight,
        gripper_width=strategy["width"] + random.uniform(-0.005, 0.005),
        caution=caution,
        scene=scene,
        pose=generate_random_pose(),
    )


def generate_dataset(num_samples: int = 100) -> List[GeneratedExperience]:
    """生成数据集"""
    experiences = []
    categories = list(OBJECT_TEMPLATES.keys())
    
    # 均匀分配各类别
    samples_per_category = num_samples // len(categories)
    remaining = num_samples % len(categories)
    
    for i, category in enumerate(categories):
        n = samples_per_category + (1 if i < remaining else 0)
        template = OBJECT_TEMPLATES[category]
        
        for _ in range(n):
            exp = generate_experience(category, template)
            experiences.append(exp)
            
    random.shuffle(experiences)
    return experiences


def generate_sample_image(exp: GeneratedExperience, output_dir: str) -> str:
    """生成示例图像（简单的占位图）"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建简单的图像
    img_size = (224, 224)
    
    # 根据类别选择背景色
    category_colors = {
        "cup": (200, 150, 100),
        "bottle": (150, 200, 150),
        "tool": (150, 150, 200),
        "fruit": (255, 200, 150),
        "vegetable": (200, 255, 200),
        "electronics": (180, 180, 200),
        "stationery": (255, 255, 200),
        "container": (200, 200, 200),
        "food_package": (255, 220, 180),
        "toy": (255, 200, 255),
        "kitchenware": (220, 220, 220),
        "cleaning": (200, 255, 255),
        "book": (240, 230, 220),
        "clothing": (255, 240, 245),
        "medicine": (240, 255, 240),
    }
    
    bg_color = category_colors.get(exp.category, (200, 200, 200))
    img = Image.new("RGB", img_size, bg_color)
    draw = ImageDraw.Draw(img)
    
    # 画一个简单的形状代表物体
    shape_color = (100, 100, 100)
    center = (img_size[0] // 2, img_size[1] // 2)
    
    if exp.category in ["cup", "bottle", "container"]:
        # 画矩形
        draw.rectangle([60, 60, 164, 164], outline=shape_color, width=3)
    elif exp.category in ["fruit", "vegetable", "ball"]:
        # 画圆形
        draw.ellipse([60, 60, 164, 164], outline=shape_color, width=3)
    else:
        # 画多边形
        draw.polygon([(112, 50), (164, 100), (150, 164), (74, 164), (60, 100)], 
                    outline=shape_color, width=2)
    
    # 添加类别文字
    try:
        draw.text((10, 10), exp.category, fill=(50, 50, 50))
    except:
        pass
    
    # 保存图像
    filename = f"{exp.category}_{hash(exp.object_name) % 10000:04d}.png"
    filepath = os.path.join(output_dir, filename)
    img.save(filepath)
    
    return filepath


def build_expanded_knowledge_base(
    num_samples: int = 100,
    output_dir: str = "./data",
    collection_name: str = "grasp_experiences_expanded",
    generate_images: bool = True,
):
    """构建扩展知识库"""
    print("="*60)
    print(f"扩展知识库构建 (目标: {num_samples} 条)")
    print("="*60)
    
    # 初始化向量库
    db_dir = os.path.join(output_dir, "chroma_db")
    vs_config = VectorStoreConfig(
        persist_directory=db_dir,
        collection_name=collection_name,
    )
    vector_store = ChromaVectorStore(vs_config)
    
    # 清空已有数据
    if vector_store.count() > 0:
        print(f"[INFO] 清空已有 {vector_store.count()} 条记录")
        vector_store.clear()
    
    # 初始化嵌入模型
    print("\n[INFO] 加载嵌入模型...")
    embedding_model = EmbeddingModel()
    
    # 生成数据
    print(f"\n[INFO] 生成 {num_samples} 条抓取经验...")
    experiences = generate_dataset(num_samples)
    
    # 统计类别分布
    category_counts = {}
    for exp in experiences:
        category_counts[exp.category] = category_counts.get(exp.category, 0) + 1
    
    print("\n[INFO] 类别分布:")
    for cat, count in sorted(category_counts.items()):
        print(f"  - {cat}: {count}")
    
    # 图像目录
    image_dir = os.path.join(output_dir, "grasp_images_expanded")
    
    # 导入数据
    print(f"\n[INFO] 导入 {len(experiences)} 条经验到向量库...")
    
    batch_size = 10
    for i in range(0, len(experiences), batch_size):
        batch = experiences[i:i+batch_size]
        print(f"\r[{i+len(batch)}/{len(experiences)}] 处理中...", end="")
        
        ids = []
        embeddings = []
        metadatas = []
        documents = []
        
        for j, exp in enumerate(batch):
            exp_id = f"exp_{i+j:04d}"
            
            # 生成图像
            if generate_images:
                image_path = generate_sample_image(exp, image_dir)
                visual_emb = embedding_model.encode_image(image_path).flatten()
            else:
                visual_emb = np.zeros(768)
            
            # 构建文本描述
            text_desc = f"{exp.category}: {exp.description}。抓取位置: {exp.grasp_position}。{exp.grasp_insight}"
            
            # 文本嵌入
            text_emb = embedding_model.encode_text(text_desc).flatten()
            
            # 元数据
            metadata = {
                "object_name": exp.object_name,
                "category": exp.category,
                "description": exp.description,
                "color": exp.color,
                "material": exp.material,
                "size": exp.size,
                "grasp_position": exp.grasp_position,
                "key_insight": exp.grasp_insight,
                "gripper_width": exp.gripper_width,
                "caution": exp.caution,
                "scene": exp.scene,
                "success": True,
                "confidence": round(random.uniform(0.85, 0.99), 2),
                "visual_embedding": json.dumps(visual_emb.tolist()),
                "timestamp": datetime.now().isoformat(),
            }
            
            ids.append(exp_id)
            embeddings.append(text_emb)
            metadatas.append(metadata)
            documents.append(text_desc)
        
        # 批量添加
        vector_store.collection.add(
            ids=ids,
            embeddings=[e.tolist() for e in embeddings],
            metadatas=metadatas,
            documents=documents,
        )
    
    print()
    
    # 统计
    count = vector_store.count()
    print(f"\n{'='*60}")
    print(f"扩展知识库构建完成!")
    print(f"- 存储路径: {db_dir}")
    print(f"- 集合名称: {collection_name}")
    print(f"- 图像路径: {image_dir}")
    print(f"- 总记录数: {count}")
    print(f"- 类别数: {len(category_counts)}")
    print(f"{'='*60}")
    
    # 保存元数据
    meta_path = os.path.join(output_dir, "knowledge_base_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "num_samples": count,
            "category_distribution": category_counts,
            "collection_name": collection_name,
        }, f, ensure_ascii=False, indent=2)
    
    return count


def main():
    parser = argparse.ArgumentParser(description="扩展抓取知识库")
    parser.add_argument("--num-samples", type=int, default=100, 
                       help="生成样本数量 (默认: 100)")
    parser.add_argument("--output-dir", type=str, default="./data",
                       help="输出目录")
    parser.add_argument("--collection", type=str, default="grasp_experiences_expanded",
                       help="集合名称")
    parser.add_argument("--no-images", action="store_true",
                       help="不生成图像")
    
    args = parser.parse_args()
    
    build_expanded_knowledge_base(
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        collection_name=args.collection,
        generate_images=not args.no_images,
    )


if __name__ == "__main__":
    main()
