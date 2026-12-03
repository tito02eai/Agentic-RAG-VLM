# GitHub 上传指南

本指南帮助你正确配置和上传 Agentic RAG-VLM 项目到 GitHub。

---

## 📋 上传前检查清单

### ✅ 1. 检查敏感信息

确保以下文件**不包含**敏感信息：

- [ ] `robot_grasp_rag/config/config.yaml` - 检查是否有 API keys、密码等
- [ ] `.env` 文件 - 应该添加到 `.gitignore`
- [ ] 任何包含路径的配置文件 - 使用相对路径或占位符

### ✅ 2. 检查大文件

以下文件应该被 `.gitignore` 排除：

- [ ] 模型权重文件 (`models/`, `*.pth`, `*.bin`, `*.safetensors`)
- [ ] 大型数据库文件 (`robot_grasp_rag/data/chroma_db/`)
- [ ] 大型数据文件 (`robot_grasp_rag/data/grasp_images/`)
- [ ] 视频文件 (`*.mp4`, `results/iros2026/videos/`)
- [ ] LaTeX 编译产物 (`paper/*.pdf`, `paper/*.aux`, `paper/*.log`)

### ✅ 3. 更新占位符

在以下文件中更新占位符：

- [ ] `README.md` - 替换 `YOUR_USERNAME` 为你的 GitHub 用户名
- [ ] `README.md` - 更新联系方式（Email、Website）
- [ ] `README.md` - 更新 HuggingFace 模型链接（如果有）
- [ ] `README.md` - 更新 arXiv 链接（如果有）

---

## 🚀 上传步骤

### Step 1: 初始化 Git 仓库

```bash
cd d:\trae_proj\Agentic-RAG-VLM

# 如果还没有初始化
git init

# 检查 .gitignore 是否生效
git status
```

### Step 2: 添加文件

```bash
# 添加所有文件（.gitignore 会自动排除大文件）
git add .

# 检查添加的文件
git status
```

**预期结果**：应该看到以下文件被添加：

```
new file:   .gitignore
new file:   LICENSE
new file:   README.md
new file:   run_full_experiments.py
new file:   paper/main.tex
new file:   paper/references.bib
new file:   paper/figures/* (图片文件)
new file:   robot_grasp_rag/**/*.py (所有 Python 代码)
new file:   robot_grasp_rag/config/config.yaml
new file:   robot_grasp_rag/requirements.txt
new file:   quantization/**/*.py (所有量化代码)
```

**不应该**包含：

```
❌ models/
❌ robot_grasp_rag/data/chroma_db/
❌ robot_grasp_rag/data/grasp_images/
❌ results/iros2026/videos/
❌ paper/*.pdf
```

### Step 3: 首次提交

```bash
git commit -m "Initial commit: Agentic RAG-VLM framework

- HAA-RAG: Hierarchical Affordance-Aware RAG for robotic grasping
- Scene Graph Constraint Reasoner for spatial reasoning
- Agentic Self-Reflective Planning with ReAct loop
- 14-type failure taxonomy and 3-level adaptive retry
- Experiments: SG (91.7%), IT (64.2%), LH (66.7%)
- IROS 2026 submission"
```

### Step 4: 创建 GitHub 仓库

1. 访问 https://github.com/new
2. 仓库名：`Agentic-RAG-VLM`
3. 描述：`Agentic RAG-VLM: Affordance-Aware Retrieval-Augmented Generation with Self-Reflective Planning for Robotic Grasping`
4. 选择 **Public**
5. **不要** 勾选 "Add a README file"、"Add .gitignore"、"Choose a license"（我们已经有了）
6. 点击 "Create repository"

### Step 5: 关联并推送

```bash
# 关联远程仓库（替换 YOUR_USERNAME）
git remote add origin https://github.com/YOUR_USERNAME/Agentic-RAG-VLM.git

# 推送代码
git branch -M main
git push -u origin main
```

---

## 📦 推荐的文件结构

上传后，你的 GitHub 仓库应该如下：

```
Agentic-RAG-VLM/
├── .gitignore
├── LICENSE
├── README.md
├── run_full_experiments.py
├── paper/
│   ├── main.tex
│   ├── references.bib
│   ├── ieeeconf.cls
│   ├── supplementary.tex
│   ├── IROS_SUBMISSION_GUIDE.md
│   └── figures/
│       ├── fig_system_overview.png
│       ├── fig_haarag_pipeline.tex
│       ├── fig_scene_graph.tex
│       └── ...
├── robot_grasp_rag/
│   ├── agent/
│   ├── core/
│   ├── simulation/
│   ├── knowledge_base/
│   ├── utils/
│   ├── config/
│   │   └── config.yaml
│   ├── scripts/
│   ├── data/
│   │   ├── knowledge_base_meta.json
│   │   └── test_image.png
│   ├── README.md
│   └── requirements.txt
├── quantization/
│   ├── quantize_autoround.py
│   ├── benchmark_quantized.py
│   └── ...
└── results/
    └── iros2026/
        ├── tables/
        │   ├── table_ablation.tex
        │   ├── table_sota.tex
        │   └── ...
        └── *.json
```

---

## 🔧 后续维护

### 添加新的实验结果

```bash
# 更新结果文件
git add results/iros2026/

# 提交
git commit -m "Add new experiment results: [description]"

# 推送
git push
```

### 更新 README

```bash
git add README.md
git commit -m "Update README: [description]"
git push
```

### 添加新特性

```bash
# 创建特性分支
git checkout -b feature/new-feature

# 开发并提交
git add .
git commit -m "Add new feature: [description]"

# 推送分支
git push origin feature/new-feature

# 在 GitHub 上创建 Pull Request
```

---

## ⚠️ 注意事项

### 1. 大文件处理

如果误将大文件添加到仓库：

```bash
# 从 Git 历史中移除大文件
git filter-branch --force --index-filter \
  'git rm --cached --ignore-unmatch path/to/large-file' \
  --prune-empty --tag-name-filter cat -- --all

# 清理
git for-each-ref --format="%(refname)" refs/original/ | xargs -n 1 git update-ref -d
git reflog expire --expire=now --all
git gc --prune=now --aggressive

# 强制推送
git push origin --force --all
```

### 2. 模型权重分享

由于模型权重文件太大，建议：

1. **使用 HuggingFace**：上传到 HuggingFace Hub，在 README 中提供下载链接
2. **使用 Git LFS**：如果必须放在 GitHub
   ```bash
   git lfs install
   git lfs track "*.bin"
   git lfs track "*.pth"
   ```

### 3. 数据分享

对于实验数据：

1. **Zenodo**：上传数据集，获取 DOI
2. **Google Drive / OneDrive**：提供下载链接
3. **HuggingFace Datasets**：创建数据集

---

## 📊 增加项目曝光度

### 1. 添加 Topics

在 GitHub 仓库页面，点击 "Manage topics"，添加：

- `robotics`
- `rag`
- `vlm`
- `robotic-grasping`
- `vision-language-models`
- `retrieval-augmented-generation`
- `agent`
- `pytorch`
- `iros`

### 2. 添加 Badge

在 README 中已经包含：

- License badge
- Python version badge
- PyTorch badge
- Paper badge

可以添加：

- arXiv badge（论文上传后）
- HuggingFace badge（数据集上传后）
- Citation badge（Google Scholar 索引后）

### 3. 分享

- Twitter / X
- LinkedIn
- Reddit (r/MachineLearning, r/robotics)
- HuggingFace Discord
- 相关 Slack 频道

---

## 📝 常见问题

### Q: 如何检查仓库大小？

```bash
# 检查仓库大小
git count-objects -vH

# 检查大文件
git rev-list --objects --all | grep "$(git verify-pack -v .git/objects/pack/*.idx | sort -k 3 -n | tail -5 | awk '{print$1}')"
```

### Q: 如何保护 main 分支？

在 GitHub 仓库设置中：
1. Settings → Branches
2. Add branch protection rule
3. Branch name pattern: `main`
4. 勾选 "Require a pull request before merging"

### Q: 如何添加 Collaborators？

在 GitHub 仓库设置中：
1. Settings → Collaborators and teams
2. Add people
3. 输入用户名或邮箱

---

## 🎯 下一步

上传完成后：

1. ✅ 检查 README 渲染是否正确
2. ✅ 测试所有链接是否有效
3. ✅ 添加项目到你的个人网站/CV
4. ✅ 准备 arXiv 提交
5. ✅ 创建项目网站（可选）
6. ✅ 录制演示视频（可选）

---

**祝上传顺利！** 🚀

如有问题，请查看 [GitHub 文档](https://docs.github.com/) 或联系项目维护者。
