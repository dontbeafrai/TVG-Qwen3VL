# TVG-Qwen3VL

**中文名称**：基于 Qwen3-VL 的细粒度视频时间片段定位方法研究与系统实现  
**英文名称**：Fine-grained Temporal Video Grounding with Qwen3-VL via Parameter-Efficient Fine-tuning and Reinforcement Learning

## 项目状态总览（全部数据为真实硬件运行结果，严禁虚标）

| 阶段 | 状态 | 验证证据 |
|------|------|----------|
| 阶段 1：环境诊断、核心架构、视频预处理与 Baseline 冒烟 | **已完成** | RTX 3060 6GB + 云端 RTX 4090 24GB 双环境验证通过 |
| 阶段 2：多数据集解析器与 Charades-STA 官方划分 | **已完成** | 三套解析器单测通过；云端全量 9,848 视频零泄漏划分（train 9,775 / val 1,074 / test 3,244） |
| 阶段 3：Baseline 测试集评测 | **已完成（全量）** | RTX 4090 BF16 `test_eval300`：`mean_tiou=0.2695`, `R@0.3=42.33%`, `R@0.5=24.00%` |
| 阶段 4：LoRA 注入与冻结校验 | **已完成** | 112 层 `q/k/v/o_proj`（6.42M，BF16 占比 0.301%），ViT/Projector/主干均 `trainable=0` |
| 阶段 5：多模态视频 SFT 训练 | **已完成（全量）** | 9,775 条 / 611 步 BF16 训练；`test_eval300`：`mean_tiou=0.5315`, `R@0.5=59.33%`, `R@0.7=37.33%` |
| 阶段 6：多模态视频 GRPO 强化学习 | **已完成（全量）** | G=4 双适配器 KL；`test_eval300`：`mean_tiou=0.5527`, `R@0.5=64.67%`, `R@0.7=38.33%` |
| 阶段 7：时间边界奖励消融（A/B/C） | **已完成（全量）** | RTX 4090 完成 `iou_only (0.5527)` / `iou_boundary (0.5504)` / `composite (0.5486)` 三组同超参对比 |
| 阶段 8：固定频率与动态粗到细抽帧 | **已完成（全量）** | `n=60, max_frames=64`：`0.5/1.0/2.0/4.0 FPS` 与零 GT `dynamic (0.5351, R@0.3=83.33%)` |
| 阶段 9：独立评测与可视化模块 | **已完成** | `evaluate.py` + `benchmark.py` + `visualize.py`（JSON/CSV/PNG 与多维度拆解导出） |
| 阶段 10：科研实验矩阵（A–E） | **A–D 已完成 / E 待数据** | 实验 A–D 已在 RTX 4090 真实完成；实验 E（ActivityNet / QVHighlights）待外部视频下载 |
| 阶段 11：Web 可视化系统（Vue 3 + FastAPI） | **已完成** | FastAPI API 测试通过；Vue 3 `vue-tsc && vite build` 零错误；已自动发现全部 5 个云端 LoRA 权重 |

## 云端 RTX 4090 24GB 原生 BF16 实测对比（Charades-STA `test_eval300`，300 个独立测试视频）

| 模型版本 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 边界误差 | 时间合法率 | 均耗时 |
|----------|-----------|-------|-------|-------|---------|-----------|--------|
| Baseline（原始 Qwen3-VL-2B BF16） | 0.2695 | 42.33% | 24.00% | 11.00% | 7.13 s | 95.67% | 3.10 s |
| + 全量 LoRA SFT（9,775 样本, `best` @ step 400） | 0.5315 | 78.00% | 59.33% | 37.33% | **3.49 s** | **100.00%** | 2.88 s |
| + GRPO `composite`（G=4, 20 steps） | 0.5486 | 79.33% | 63.33% | 37.33% | 3.52 s | **100.00%** | 2.88 s |
| + GRPO `iou_boundary`（G=4, 20 steps） | 0.5504 | 80.33% | 64.33% | **38.33%** | 3.51 s | 99.67% | 3.07 s |
| **+ GRPO `iou_only`（G=4, 20 steps）** | **0.5527** | **80.67%** | **64.67%** | **38.33%** | 3.50 s | 99.67% | **2.87 s** |

## 本地 RTX 3060 6GB 验证对比（Charades-STA 官方测试子集 n=30，4-bit NF4）

| 模型 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 边界误差 | 均耗时 |
|------|-----------|-------|-------|-------|---------|--------|
| Baseline | 0.1035 | 13.33% | 0.00% | 0.00% | 8.84 s | 2.42 s |
| + LoRA SFT (4 steps) | 0.3069 | 40.00% | 26.67% | 13.33% | 5.21 s | 2.40 s |
| + LoRA SFT + GRPO (G=4, 2 steps) | **0.3781** | **60.00%** | **40.00%** | **16.67%** | **4.79 s** | **2.37 s** |

详细实验、消融分析、抽帧频率对比、多维度拆解与图表见 [docs/experiment_report.md](docs/experiment_report.md)。

## 快速启动

### 1. 运行全量测试（22/22 通过）

```powershell
$env:PYTHONPATH = "E:\TVG-Qwen3VL"
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

### 2. 启动 Web 可视化系统

```powershell
# 终端 1：启动 FastAPI 后端
$env:PYTHONPATH = "E:\TVG-Qwen3VL"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 终端 2：启动 Vue 3 前端
cd frontend
npm run dev
```

打开 `http://127.0.0.1:5173`，上传视频、输入自然语言描述、选择模型（自动发现 `baseline` / `sft` / `grpo` 权重）、点击开始定位即可在时间轴上高亮并点击跳转预测区间。

### 3. 核心 CLI 命令

```powershell
# 单视频推理
python scripts/run_baseline.py --profile local --video data/videos/qwen_sample_baby.mp4 --query "A baby is sitting and reading a book."

# LoRA SFT（云端切换 --profile cloud）
python scripts/run_sft.py --profile local --max-train-samples 16 --max-eval-samples 6 --max-steps 4

# GRPO 强化学习（支持 --scheme iou_only | iou_boundary | composite）
python scripts/run_grpo.py --profile local --sft-adapter checkpoints/sft/local_smoke/final --scheme composite

# 抽帧对比
python scripts/run_sampling_exp.py --profile local --adapter checkpoints/sft/local_smoke/final --modes 0.5 1.0 2.0 dynamic
```

## 文档导航（12 份完整复现与答辩文档）

- [本地/云端协同方案](docs/local_cloud_plan.md)
- [环境搭建与复现指南](docs/environment_setup.md)
- [数据集准备与官方划分](docs/datasets_guide.md)
- [Baseline 运行文档](docs/baseline_guide.md)
- [SFT 训练文档](docs/sft_guide.md)
- [GRPO 训练文档](docs/grpo_guide.md)
- [模型与 Web 部署文档](docs/deployment_guide.md)
- [FastAPI 接口文档](docs/api_docs.md)
- [实验结果报告与云端命令](docs/experiment_report.md)
- [系统架构与核心算法原理](docs/architecture.md)
- [答辩 PPT 内容脚本（12 页）](docs/defense_ppt.md)
- [复试/答辩常见技术问答](docs/defense_qa.md)

依赖版本锁定文件：[requirements.lock.txt](requirements.lock.txt)（Windows 本地） / [requirements.cloud.lock.txt](requirements.cloud.lock.txt)（Linux RTX 4090）。
