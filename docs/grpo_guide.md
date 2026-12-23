# GRPO 多模态视频强化学习训练文档

## 1. 为什么在 SFT 后使用 GRPO？

SFT 优化的是 Token 级交叉熵，无法直接优化连续区间重合度 tIoU。本项目在 [src/training/train_grpo.py](../src/training/train_grpo.py) 中直接基于真实视频多模态输入实现了 GRPO（Group Relative Policy Optimization）。

## 2. 核心机制

1. **组内采样**：对同一视频与 Query，使用当前策略以 `temperature=0.9, top_p=0.95` 生成 `G=4` 个候选时间区间（使用 `torch.no_grad()` 与 `.clone()` 确保不产生推理张量反传冲突）。
2. **复合奖励函数**（[src/training/reward.py](../src/training/reward.py)）：
   - `R_iou = intersection / union`
   - `R_boundary = 1 - (|pred_start - gt_start| + |pred_end - gt_end|) / (2 * duration)`
   - `R_format = 1`（合法 JSON 且含数值 `start_time`/`end_time`）否则 `0`
   - `R_valid = 1`（满足 `0 <= start < end <= duration`）否则 `0`
   - 预设三套消融方案：
     - A (`iou_only`)：`1.0 * R_iou`
     - B (`iou_boundary`)：`0.75 * R_iou + 0.25 * R_boundary`
     - C (`composite`)：`0.6 * R_iou + 0.2 * R_boundary + 0.1 * R_format + 0.1 * R_valid`
   - **安全边界**：非法 JSON 或越界/颠倒区间施加显式负向惩罚（且总分严格截断至 ≤ `-0.05`）；组内完全重复的预测施加 `0.05` 去重惩罚维持探索多样性。
3. **组内相对优势**：`A_i = (R_i - mean(R)) / (std(R) + eps)`。
4. **双适配器低显存 KL 正则**：仅加载一份基座模型，挂载 `"policy"`（可训练）和 `"ref"`（冻结的 SFT LoRA 副本）两个适配器，无需显存翻倍即可计算非负 Schulman KL 近似 `exp(log_ref - log_pol) - (log_ref - log_pol) - 1`。

## 3. 运行命令

### 单组本地验证（6GB 4-bit）
```powershell
$env:PYTHONPATH = "E:\TVG-Qwen3VL"; $env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts/run_grpo.py `
  --config configs/grpo.yaml --profile local `
  --sft-adapter checkpoints/sft/local_smoke/final `
  --scheme composite --group-size 4 --grad-accum 2 --max-steps 2 `
  --output-dir checkpoints/grpo/local_smoke `
  --experiment-dir experiments/grpo/local_smoke
```

### 云端三组奖励消融（A / B / C）
```bash
for SCHEME in iou_only iou_boundary composite; do
  python scripts/run_grpo.py \
    --config configs/grpo.yaml --profile cloud \
    --sft-adapter checkpoints/sft/cloud_bf16/best \
    --scheme "$SCHEME" --group-size 4 --grad-accum 4 --max-steps 20 \
    --output-dir "checkpoints/grpo/cloud_${SCHEME}" \
    --experiment-dir "experiments/cloud_4090/grpo_${SCHEME}"
done
```

> **权重路径提示**：由于 PEFT 多适配器命名机制，GRPO 最终策略权重保存在 `checkpoints/grpo/<run>/final/policy/` 目录下。后端 `ModelRegistry` 会自动扫描并发现该路径。
