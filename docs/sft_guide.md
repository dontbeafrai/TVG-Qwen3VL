# LoRA SFT 多模态监督微调文档

## 1. 核心设计

- **冻结策略**（[src/models/lora.py](../src/models/lora.py)）：
  - 冻结视觉编码器（ViT）与多模态投影层（Merger/Projector）以及语言主干权重。
  - 动态扫描全部 `nn.Linear` 与 `bitsandbytes.nn.Linear4bit` 层，仅对语言解码器 28 层中的 `q_proj`、`k_proj`、`v_proj`、`o_proj`（共 **112 个线性层**）注入 LoRA（`r=16, lora_alpha=32, lora_dropout=0.05`）。
  - 可训练参数：**6,422,528**（BF16 下占总参数 **0.3010%**；4-bit 量化存储口径下占 **0.5230%**）。
  - 严禁静默跳过：若目标模块名缺失直接抛出 `RuntimeError`。
- **多模态输入与 Answer-Only Mask**（[src/training/collator.py](../src/training/collator.py)）：
  - 通过官方 `Qwen3VLProcessor` 传入真实 `pixel_values_videos`、`video_grid_thw`、`video_metadata`。
  - 将 `<|im_start|>assistant\n` 之前的全部 Token 的 `labels` 置为 `-100`，仅对目标 JSON 答案与 `<|im_end|>` 计算交叉熵损失。
- **工程保障**（[src/training/trainer.py](../src/training/trainer.py)）：
  - 每次前向/生成前清空 `rope_deltas` 缓存。
  - 第一步优化后强制快照校验 LoRA 张量确实发生变化（`lr > 0` 时若未变化直接报错）。
  - 支持梯度累积、Cosine Warmup、定期验证集生成评测（tIoU）、TensorBoard 日志与完整断点恢复（adapter + optimizer + scheduler + RNG + step）。

## 2. 运行命令

### 本地 6GB QLoRA 冒烟验证
```powershell
$env:PYTHONPATH = "E:\TVG-Qwen3VL"; $env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts/run_sft.py `
  --config configs/sft.yaml --profile local `
  --max-train-samples 16 --max-eval-samples 6 --max-steps 4 `
  --output-dir checkpoints/sft/local_smoke `
  --experiment-dir experiments/sft/local_smoke
```

### 云端 RTX 4090 全量原生 BF16 训练
```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 python scripts/run_sft.py \
  --config configs/sft.yaml --profile cloud \
  --output-dir checkpoints/sft/cloud_bf16 \
  --experiment-dir experiments/cloud_4090/sft_bf16
```

### 断点续训
```bash
python scripts/run_sft.py --config configs/sft.yaml --profile cloud \
  --resume checkpoints/sft/cloud_bf16/checkpoint-200
```

### 启动 TensorBoard
```bash
tensorboard --logdir logs/tensorboard/sft --host 127.0.0.1 --port 6006
```
