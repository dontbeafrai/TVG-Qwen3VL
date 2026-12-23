# 环境搭建与复现指南（Windows / Linux / 云端 GPU）

## 1. 基础环境要求

- Python **3.11**（已实测 `3.11.6`）
- Node.js **18+**（用于 Vue 3 前端，已实测 `v18.19.0`）
- NVIDIA GPU + CUDA 驱动（本地最低 6 GB VRAM 跑 4-bit 推理/冒烟训练；云端推荐 ≥24 GB VRAM 如 RTX 4090 / L40S / A100）
- MySQL 8.0（可选，默认使用 SQLite `data/tvg_web.db` 实现零配置本地启动）

## 2. Python 算法与后端环境

```bash
# 1. 创建虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / Cloud:
source .venv/bin/activate

# 2. 安装 CUDA 版 PyTorch（按驱动选择 cu126 / cu124）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. 安装项目依赖
pip install -r requirements.txt

# 4. 可选（Linux 云端加速）：
pip install decord flash-attn
```

## 3. 模型权重准备

推荐使用本项目自带的多线程断点续传下载脚本（默认从 `hf-mirror.com` 下载至 `data/models/Qwen3-VL-2B-Instruct`）：

```bash
python scripts/download_model.py --endpoint https://hf-mirror.com --workers 16
```

## 4. 环境自检

```bash
python scripts/check_environment.py --save-json experiments/baseline/env_check.json
```

> **Transformers 5.x 注意事项**：`transformers>=5.27` 默认尝试联网加载 Hub `kernels`。离线运行务必保持 `model.use_kernels: false`（已在 [src/models/qwen_loader.py](../src/models/qwen_loader.py) 默认设置），并设置 `HF_HUB_OFFLINE=1`。

## 5. 数据库切换（SQLite ↔ MySQL）

默认使用 SQLite（无需额外安装）。如需切换为 MySQL：

```bash
# Windows PowerShell
$env:DATABASE_URL = "mysql+pymysql://root:password@127.0.0.1:3306/tvg_qwen3vl?charset=utf8mb4"
# Linux
export DATABASE_URL="mysql+pymysql://root:password@127.0.0.1:3306/tvg_qwen3vl?charset=utf8mb4"
```

启动 FastAPI 时会自动通过 SQLAlchemy 2.x `Base.metadata.create_all()` 创建 `videos` 与 `inference_tasks` 表。

## 6. 前端构建与启动

```bash
cd frontend
npm install
npm run dev      # 开发模式 (http://127.0.0.1:5173，自动代理 /api -> 127.0.0.1:8000)
npm run build    # 生产构建
```

后端启动：

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
