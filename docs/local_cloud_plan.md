# 本地开发与云端 GPU 协同方案（TVG-Qwen3VL）

## 1. 实测硬件基线（2026-12-21 自动检测）

| 项目 | 实测值 | 影响评估 |
|------|--------|----------|
| 操作系统 | Windows 11 Pro (10.0.26100) | 原生 Windows 路径，未安装 WSL2 |
| CPU | AMD Ryzen 7 6800H (8C / 16T) | 数据预处理、PyAV 解码充足 |
| 内存 RAM | 15.19 GB 总量（当前空闲 2.7 GB） | **偏紧**：加载模型须启用 `low_cpu_mem_usage=True`，关闭无关桌面程序 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU | Compute Capability 8.6（支持 BF16/FP16/SDPA） |
| 显存 VRAM | **6144 MiB (6.0 GB)**（当前空闲 ~4.0 GB） | **非 8GB**；无法直接 BF16 全量训练或 GRPO；4-bit NF4 量化可跑真实推理与极小规模调试 |
| CUDA 驱动 | Driver 572.83 / CUDA 12.8 | 支持 PyTorch `cu126` 轮子 |
| 磁盘空间 | E: 盘可用 **246.7 GB** | 充足（Qwen3-VL-2B 权重约 4.0 GB，Charades-STA 视频约 10–15 GB） |
| 环境工具 | Python 3.11.6 (`.venv`) / Node v18.19.0 / Git 2.45.1 | 前后端开发环境完备 |

## 2. 本地 6GB 显存能力边界

- **可以完成**：
  - 完整项目架构开发、单元测试、数据集解析与 JSONL 清洗。
  - PyAV 视频解码、精确 PTS 时间戳抽帧与缓存。
  - `Qwen3-VL-2B-Instruct` **4-bit NF4 量化** Baseline 真实视频推理（weights ~1.4 GB + 视觉/KV cache ~1.5–2.2 GB，总显存 ~3.0–3.6 GB，16 帧 / `max_pixels=65536`）。
  - 小样本（2–10 条）QLoRA SFT 流程连通性冒烟测试（gradient checkpointing + batch=1 + 12 帧）。
  - FastAPI 后端、Vue 3 + TypeScript + Element Plus + ECharts 前端开发及本地 4-bit 真实推理联调。
- **不适合本地完成（需云端 GPU）**：
  - Charades-STA 全量训练集（~12,408 条标注）完整 3-epoch BF16 LoRA SFT。
  - GRPO 强化学习（每条样本需生成 G=4 个候选序列 + 参考策略 KL 约束，显存与吞吐需求高）。
  - 0.5 / 1 / 2 / 4 FPS 全量抽帧频率对比实验（尤其 4 FPS 视觉 token 数显著增加）。
  - ActivityNet Captions（长视频）/ QVHighlights 跨数据集大规模评测。

## 3. 推荐云端 GPU 配置

| 任务 | 最低推荐 | 舒适推荐 | 对应 Profile |
|------|----------|----------|--------------|
| 全量 Baseline / 采样对比 | RTX 3090 / 4090 (24GB) | RTX 4090 (24GB) / L40S | `--profile cloud` |
| LoRA SFT (BF16, r=16) | RTX 4090 (24GB) | A100 40GB / 80GB | `--profile cloud` |
| GRPO (G=4, BF16, LoRA) | RTX 4090 (24GB, grad_ckpt) | A100 40GB / 80GB | `--profile cloud` |

## 4. 统一代码库协同机制

本地与云端共用**同一份代码与 YAML 配置**，仅通过 `--profile` 参数切换：

```bash
# 本地 RTX 3060 Laptop 6GB（自动启用 4-bit NF4、16帧限制、低像素预算）
python scripts/run_baseline.py --config configs/baseline.yaml --profile local --video data/videos/xxx.mp4 --query "..."

# 云端 RTX 4090 / A100（自动启用 BF16、64帧、高像素预算、无量化）
python scripts/run_baseline.py --config configs/baseline.yaml --profile cloud --manifest data/splits/charades_sta_test.jsonl
```

### 同步流程
1. 本地完成代码实现、单元测试、4-bit 冒烟测试 → `git push`。
2. 云端拉取代码，使用 `requirements.txt`（可选加装 `flash-attn` 与 `decord`）搭建环境。
3. 云端执行完整 Baseline / SFT / GRPO / 消融 / 泛化实验。
4. 将 `checkpoints/sft/final`、`checkpoints/grpo/final`（仅 LoRA 权重，约数十 MB）和 `experiments/*`（真实日志与 JSON/CSV 指标）回传本地。
5. 本地 Web 系统直接加载回传的 LoRA 权重（4-bit 或云端 API 切换）进行可视化演示。
