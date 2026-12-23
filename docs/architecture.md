# 系统技术架构与核心算法原理

## 1. 总体架构

```text
完整视频 + 自然语言 Query
   ↓ PyAV 解码（保留真实 container PTS * time_base）
帧采样器（固定 0.5/1/2/4 FPS 或动态粗到细采样 + NPZ 磁盘缓存）
   ↓ 虚拟毫秒时钟 metadata (fps=1000, frames_indices=round(pts*1000))
Qwen3VLProcessor → <t seconds><|vision_start|><|video_pad|>...<|vision_end|>
   ↓ Interleaved M-RoPE + DeepStack Vision Encoder (冻结)
Qwen3-VL-2B-Instruct Language Backbone (冻结) + LoRA (q/k/v/o_proj, 112层)
   ├── 阶段 3: Baseline 零样本推理
   ├── 阶段 5: LoRA SFT（仅对 assistant 答案 Token 计算交叉熵损失）
   └── 阶段 6: GRPO 强化学习（G=4 采样 + 时间边界奖励 + 双适配器 KL 约束）
   ↓
严格 JSON 解析与合法性校验 → tIoU / Recall@k / 多维统计评测 → FastAPI + Vue 3 可视化
```

## 2. 关键技术实现与原理

### 2.1 为什么选择 Qwen3-VL-2B-Instruct？
- 原生多模态架构 `Qwen3VLForConditionalGeneration`：24 层视觉编码器（`patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`），DeepStack 多层视觉特征注入（`[5, 11, 17]`），28 层语言解码器（`hidden_size=2048`）。
- 语言主干采用 **Interleaved M-RoPE**（`mrope_section=[24, 20, 20]`），把时间、高度、宽度三维位置信息联合编码。
- 权重仅 4.06 GB（BF16），4-bit NF4 量化后显存占用约 **1.6–1.7 GB**，可在 RTX 3060 6GB 本地完成推理、QLoRA 训练验证与 Web 演示。

### 2.2 精确 PTS 时间戳对齐机制（避免 VFR 时间漂移）
通过查阅已安装的 `transformers/models/qwen3_vl/processing_qwen3_vl.py`，Qwen3-VL 按 `curr_time = frames_indices[i] / fps`（每 2 帧取均值）在视频 Token 前插入 `<t seconds>`。本项目在 [src/data/video_loader.py](../src/data/video_loader.py) 的 `to_qwen_video_metadata()` 中使用**虚拟毫秒时钟**（`fps=1000`, `frames_indices=round(pts*1000)`），实测与 PyAV 真实帧 PTS 均值误差 ≤ 0.05 s，彻底消除 VFR / 非整数帧率漂移。

### 2.3 `rope_deltas` 缓存重置（关键兼容性修复）
`Qwen3VLModel` 在多模态推理时会缓存 `self.rope_deltas`。在批量推理（不同视频长度）或 SFT/GRPO 交替执行 `generate()` 与 `forward()` 时，旧的 `rope_deltas` 会导致位置编码错位。本项目通过 `reset_qwen_rope_deltas(model)` 在每次推理与前向传播前强制清空该缓存。

### 2.4 LoRA 精确注入与主干冻结
[src/models/lora.py](../src/models/lora.py) 动态扫描模型全部 `nn.Linear` 与 `bitsandbytes.nn.Linear4bit` 层，显式排除 `visual` / `vision_tower` / `merger` / `projector` 模块，仅对语言模型 28 层注意力中的 `q_proj`、`k_proj`、`v_proj`、`o_proj`（共 **112 个线性层**）注入 LoRA（`r=16, alpha=32, dropout=0.05`）。若任一目标模块缺失，直接抛错拒绝静默跳过。

### 2.5 多模态 SFT 损失掩码
[src/training/collator.py](../src/training/collator.py) 使用官方 Processor 将完整视频张量 `pixel_values_videos` 与文本拼接，随后将 `<|im_start|>assistant\n` 之前的全部 Token（系统/视频/用户提示）的 `labels` 置为 `-100`，确保交叉熵损失：
$$L_{\text{SFT}} = -\sum_t \log P(y_t \mid y_{<t}, V, Q)$$
仅在目标 JSON 答案及 `<|im_end|>` 上回传梯度。

### 2.6 GRPO 强化学习与双适配器 KL 正则
[src/training/train_grpo.py](../src/training/train_grpo.py) 直接在真实视频多模态输入上实现 GRPO：
- **组采样**：同一 `(video, query)` 以 `temperature=0.9` 采样 `G=4` 个候选时间区间。
- **复合奖励**（[src/training/reward.py](../src/training/reward.py)）：
  - `R = 0.6 * R_iou + 0.2 * R_boundary + 0.1 * R_format + 0.1 * R_valid`
  - 非法 JSON / 越界 / 颠倒区间施加显式负向惩罚（且总分严格截断至 ≤ -0.05）。
  - 组内重复预测施加轻度去重惩罚（0.05）鼓励探索。
- **优势归一化**：`A_i = (R_i - mean(R)) / (std(R) + eps)`。
- **低显存参考策略**：在同一基座模型上同时挂载 `"policy"`（可训练）与 `"ref"`（冻结 SFT LoRA）两个适配器，无需加载两份基座权重即可计算精确的非负 Schulman KL 惩罚 `exp(log_ref - log_pol) - (log_ref - log_pol) - 1`。

### 2.7 零泄漏动态粗到细抽帧
[src/models/dynamic_sampler.py](../src/models/dynamic_sampler.py) 严禁使用 Ground Truth 决定采样区域（`allow_gt_proposal=False`）：
1. **粗定位**：0.25 FPS 低频全局抽帧（6–10 帧）推理生成候选窗口 `[s_c, e_c]`。
2. **局部加密**：在 `[s_c - pad, e_c + pad]` 内以 2.0 FPS 密集采样，并与全局锚点帧合并，严格受限于 `max_total_frames`。
3. **精定位**：基于合并帧与真实 PTS 时间戳输出最终起止时间。
