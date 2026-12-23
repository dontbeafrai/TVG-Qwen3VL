# 实验结果报告（TVG-Qwen3VL）

> **诚信声明**：以下全部数值均来自真实硬件运行日志与 JSON 文件（**云端 RTX 4090 24GB 原生 BF16 全量 Charades-STA 实验** + **本地 RTX 3060 Laptop 6GB 4-bit NF4 验证实验**），未编造任何数据。跨数据集泛化实验（ActivityNet Captions / QVHighlights）解析器与 CLI 已就绪，当前状态明确标记为「待下载外部数据集视频后运行」。

## 1. 云端 RTX 4090 24GB 原生 BF16 全量实验结果

### 1.1 运行环境与全量数据集说明
- 硬件配置：`NVIDIA GeForce RTX 4090`（24GB VRAM，CC 8.9，Driver `580.196.07`，原生 BF16）、12 vCPU、94.29 GiB RAM（见 `experiments/cloud_4090/env_4090.json`）。
- 数据集：**官方 Charades-STA 480p 全量视频（9,848 个原始 FPS `.mp4` 视频）**，严格遵循官方划分与视频级零泄漏校验（`verify_no_video_leakage == {}`）：
  - `charades_sta_train.jsonl`：**9,775 条**（4,425 个唯一视频）
  - `charades_sta_val.jsonl`：**1,074 条**（492 个唯一视频）
  - `charades_sta_test.jsonl`：**3,244 条**（1,246 个唯一视频）
  - 统一主评测集 `data/splits/charades_sta_test_eval300.jsonl`：**300 条**（均匀抽取自 300 个唯一官方测试视频，`max_frames=32`，`max_pixels=128000`，原生 BF16）。
- 可训练参数统计（LoRA `r=16, alpha=32, dropout=0.05`，仅语言模型 112 个 `q/k/v/o_proj` 层）：
  - SFT 阶段：`6,422,528 / 2,133,954,560`（**0.301%**）；ViT（306.2M）、Projector（100.7M）、LLM 主干（1.721B）均为 `trainable=0`。
  - GRPO 阶段：双适配器（`policy` 可训练 + `ref` 冻结 SFT LoRA），`6,422,528 / 2,140,377,088`（**0.3001%**）。

### 1.2 实验 A：主模型训练方式对比（`test_eval300`，原生 BF16）

来源文件：`experiments/cloud_4090/master_summary_4090.json`；对比图：`experiments/cloud_4090/model_comparison_4090.png`

| 模型版本 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | JSON合法率 | 时间合法率 | 平均边界误差 | 均耗时 |
|----------|-----------|-------|-------|-------|-----------|-----------|-------------|--------|
| **Baseline（原始 Qwen3-VL-2B BF16）** | 0.2695 | 42.33% | 24.00% | 11.00% | 100.00% | 95.67% | 7.1339 s | 3.097 s |
| **+ 全量 LoRA SFT（`best` @ step 400）** | 0.5315 | 78.00% | 59.33% | 37.33% | 100.00% | **100.00%** | **3.4920 s** | 2.877 s |
| **+ 全量 LoRA SFT + GRPO（`iou_only`, 20 steps）** | **0.5527** | **80.67%** | **64.67%** | **38.33%** | 100.00% | 99.67% | 3.4984 s | **2.871 s** |
| **相对 Baseline 绝对提升** | **+28.32 pp** | **+38.34 pp** | **+40.67 pp** | **+27.33 pp** | 0.00 pp | +4.00 pp | **-3.6355 s** | -0.226 s |

- **SFT 训练过程**（`experiments/cloud_4090/sft_bf16/train_result.json`）：全量 9,775 条训练样本、1 个完整 Epoch（611 步，`grad_accum=16`，`lr=1e-4`，训练显存约 15.87 GB）；验证集 `val80` 在 `step 200 / 400 / 600` 分别为 `0.4064 / 0.4471 / 0.4314`，选取 `step 400` 最优权重 `checkpoints/sft/cloud_bf16/best` 进入正式评测与 GRPO。
- **权重更新核验**：SFT `changed_tensors=112/224`（`updated=true`），GRPO `changed_tensors=224/224`（`updated=true`）。

### 1.3 实验 C：时间边界奖励函数消融（`test_eval300`，同超参 3 组对比）

来源文件：`experiments/cloud_4090/master_summary_4090.json`；消融图：`experiments/cloud_4090/reward_ablation_4090.png`  
统一超参：`G=4`，`grad_accum=4`，`max_steps=20`，`beta_kl=0.04`，双适配器 SFT Reference KL，均从 `checkpoints/sft/cloud_bf16/best` 初始化。

| 奖励方案 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 时间合法率 | 平均边界误差 | 均耗时 |
|----------|-----------|-------|-------|-------|-----------|-------------|--------|
| 参考：全量 SFT（未做 GRPO） | 0.5315 | 78.00% | 59.33% | 37.33% | 100.00% | 3.4920 s | 2.877 s |
| **A：`iou_only`（仅 tIoU）** | **0.5527** | **80.67%** | **64.67%** | **38.33%** | 99.67% | **3.4984 s** | **2.871 s** |
| **B：`iou_boundary`（tIoU + 边界误差）** | 0.5504 | 80.33% | 64.33% | **38.33%** | 99.67% | 3.5051 s | 3.071 s |
| **C：`composite`（综合奖励）** | 0.5486 | 79.33% | 63.33% | 37.33% | **100.00%** | 3.5234 s | 2.882 s |

> **诚实科研分析**：
> 1. 全部 3 种 GRPO 方案在 `test_eval300` 上均显著超越全量 SFT（`Mean tIoU` 提升 `+1.71 ~ +2.12 pp`，`R@0.5` 提升 **`+4.00 ~ +5.34 pp`**）。
> 2. 在全量 SFT 已将 JSON 合法率与时间合法率训练至 `100.00%` 的前提下，纯 `iou_only` 保留了最锐利的组内相对优势信号，取得最高 `Mean tIoU`（`0.5527`）与 `R@0.5`（`64.67%`）；而 `composite` 方案以约 `0.41 pp` 的 `Mean tIoU` 代价换取了 `100.00%` 的时间合法率。该结果直接验证了“更复杂的奖励函数并不在所有指标上自动最优”，需结合前置 SFT 阶段状态权衡设计。

### 1.4 实验 B：抽帧频率与零 GT 动态抽帧对比（`n=60`, `max_frames=64`）

来源文件：`experiments/cloud_4090/sampling_60/sampling_comparison.json`；对比图：`experiments/cloud_4090/sampling_60/sampling_comparison.png`  
使用模型：`checkpoints/grpo/cloud_iou_only/final/policy`（原生 BF16，无截断瓶颈上限 64 帧）。

| 抽帧模式 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 平均边界误差 | 平均总帧数 | 均耗时 | 峰值显存 |
|----------|-----------|-------|-------|-------|-------------|-----------|--------|----------|
| `fps_0.5` | 0.5024 | 76.67% | 53.33% | 28.33% | 3.676 s | 16.33 | 3.493 s | 4,455.0 MB |
| `fps_1.0` | 0.5303 | 81.67% | 60.00% | 31.67% | 3.866 s | 29.63 | **2.870 s** | 4,567.5 MB |
| `fps_2.0` | 0.5252 | 78.33% | 61.67% | **35.00%** | 3.453 s | 58.60 | 4.204 s | 5,025.1 MB |
| `fps_4.0` | 0.5245 | 78.33% | **63.33%** | **35.00%** | 3.508 s | 64.00 | 4.314 s | 5,025.1 MB |
| **`dynamic`（粗到细，零 GT）** | **0.5351** | **83.33%** | 61.67% | 28.33% | **3.323 s** | 52.53 | 6.552 s | 4,792.6 MB |

- 提升固定抽帧率（`0.5 → 1.0 → 2.0 → 4.0 FPS`）显著提升高阈值定位能力（`R@0.5` 从 `53.33%` 升至 `63.33%`，`R@0.7` 从 `28.33%` 升至 `35.00%`），但耗时与显存同步上升。
- **`dynamic` 零 GT 泄漏动态抽帧**以低于 `2.0/4.0 FPS` 的平均总帧数（`52.53` 帧）取得了最高的 **`Mean tIoU`（`0.5351`）**、最高的 **`R@0.3`（`83.33%`）** 和最低的**平均边界误差（`3.323 s`）**；代价是两阶段推理耗时增加（`6.552 s`）。

### 1.5 实验 D：多维度细粒度拆解（GRPO `iou_only`，`test_eval300`）

来源文件：`experiments/cloud_4090/eval_grpo_iou_only_test300/grpo_iou_only_report.json`；时间轴可视化：`experiments/cloud_4090/eval_grpo_iou_only_test300/grpo_iou_only_timeline.png`

**按动作持续时间统计（`by_moment_duration`）**

| 动作时长 | 样本数 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 平均边界误差 |
|----------|--------|-----------|-------|-------|-------|-------------|
| `<3s` | 1 | 0.0636 | 0.00% | 0.00% | 0.00% | 5.150 s |
| `3-10s` | 247 | 0.5538 | **81.38%** | **65.99%** | 38.06% | **3.194 s** |
| `>10s` | 52 | **0.5565** | 78.85% | 59.62% | **40.38%** | 4.907 s |

**按视频总长度统计（`by_video_length`）**

| 视频时长 | 样本数 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 平均边界误差 |
|----------|--------|-----------|-------|-------|-------|-------------|
| `<=30s` | 107 | **0.5938** | **85.05%** | **71.96%** | **43.93%** | **2.131 s** |
| `30-90s` | 193 | 0.5298 | 78.24% | 60.62% | 35.23% | 4.249 s |

**按动作类别统计（`by_action_category`）**

| 动作类别 | 样本数 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 平均边界误差 |
|----------|--------|-----------|-------|-------|-------|-------------|
| `walk/run/enter` | 15 | **0.6585** | **93.33%** | **86.67%** | **53.33%** | **1.826 s** |
| `light/door/window` | 15 | 0.6204 | 86.67% | 73.33% | 46.67% | 2.587 s |
| `open/close` | 75 | 0.5924 | 86.67% | 69.33% | 45.33% | 2.897 s |
| `eat/drink/cook` | 33 | 0.5732 | 78.79% | 66.67% | 39.39% | 3.584 s |
| `sit/stand/lie` | 28 | 0.5689 | 82.14% | 64.29% | 35.71% | 3.079 s |
| `phone/book/screen` | 10 | 0.5397 | 90.00% | 70.00% | 10.00% | 4.060 s |
| `hold/pick/put` | 97 | 0.5188 | 76.29% | 59.79% | 36.08% | 3.771 s |
| `clean/dress` | 12 | 0.4747 | 66.67% | 50.00% | 33.33% | 5.772 s |
| `other` | 15 | 0.3947 | 66.67% | 46.67% | 20.00% | 5.737 s |

### 1.6 已生成的论文级图表与报告文件
- 主模型对比图：[model_comparison_4090.png](../experiments/cloud_4090/model_comparison_4090.png)
- 奖励消融对比图：[reward_ablation_4090.png](../experiments/cloud_4090/reward_ablation_4090.png)
- 抽帧频率与动态抽帧对比图：[sampling_comparison.png](../experiments/cloud_4090/sampling_60/sampling_comparison.png)
- 预测/真实时间轴对比图：[grpo_iou_only_timeline.png](../experiments/cloud_4090/eval_grpo_iou_only_test300/grpo_iou_only_timeline.png) / [sft_timeline.png](../experiments/cloud_4090/sft_eval_test300/sft_timeline.png)

---

## 2. 本地 RTX 3060 Laptop 6GB（4-bit NF4）验证记录

### 2.1 实验数据说明
- 数据集：**Charades-STA**（官方标注 `charades_sta_train.txt` / `charades_sta_test.txt`）
- 本地通过 HTTP Range 从官方 AllenAI `Charades_v1_480.zip` 按需提取的视频子集（零泄漏断言 `verify_no_video_leakage == {}`）：
  - `data/splits/charades_sta_train.jsonl`：274 条（125 个唯一视频）
  - `data/splits/charades_sta_val.jsonl`：25 条（14 个唯一视频）
  - `data/splits/charades_sta_test.jsonl`：257 条（93 个唯一视频；清洗时自动剔除 51 条 `exceeds_duration` 异常标注）
- 评测口径：全部本地模型对比均使用**同一批 30 条官方测试集样本**、固定 `1.0 FPS`、`max_frames=16`、`max_pixels=65536`、4-bit NF4。

### 2.2 本地主模型验证（n=30）

| 模型版本 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | JSON合法率 | 时间合法率 | 平均边界误差 | 均耗时 | 峰值显存 |
|----------|-----------|-------|-------|-------|-----------|-----------|-------------|--------|----------|
| Baseline（原始 Qwen3-VL-2B） | 0.1035 | 0.1333 | 0.0000 | 0.0000 | 1.0000 | 0.9333 | 8.8446 s | 2.42 s | 1,677 MB |
| + LoRA SFT（4 steps, 16 样本） | 0.3069 | 0.4000 | 0.2667 | 0.1333 | 1.0000 | 1.0000 | 5.2117 s | 2.40 s | 1,699 MB |
| + LoRA SFT + GRPO（G=4, 2 steps, 复合奖励） | **0.3781** | **0.6000** | **0.4000** | **0.1667** | 1.0000 | 1.0000 | **4.7850 s** | **2.37 s** | 1,702 MB |

- **LoRA SFT**（`experiments/sft/local_smoke/`）：可训练参数 `6,422,528 / 1,227,984,896`（0.5230%），Loss `0.74121 → 0.63911 → 0.40327 → 0.30845`，训练峰值显存 **3,824.9 MB**。
- **GRPO**（`experiments/grpo/local_smoke/`）：`G=4`, `beta_kl=0.04`，224/224 张量更新，训练峰值显存 **3,157.2 MB**。

### 2.3 本地抽帧验证（n=10，基于 SFT 权重）

来源文件：`experiments/sampling/sampling_comparison.json`

| 抽帧模式 | Mean tIoU | R@0.3 | R@0.5 | R@0.7 | 平均边界误差 | 平均总帧数 | 均耗时 | 峰值显存 |
|----------|-----------|-------|-------|-------|-------------|-----------|--------|----------|
| `fps_0.5` | 0.2605 | 0.2000 | 0.2000 | 0.0000 | 3.645 s | 14.8 | 2.78 s | 1,700.3 MB |
| `fps_1.0` | 0.2271 | 0.2000 | 0.2000 | 0.0000 | 3.800 s | 16.0* | 2.38 s | 1,700.3 MB |
| `fps_2.0` | 0.2271 | 0.2000 | 0.2000 | 0.0000 | 3.800 s | 16.0* | 2.59 s | 1,700.3 MB |
| **`dynamic`（粗到细，零GT）** | **0.3764** | **0.7000** | 0.2000 | **0.1000** | **3.030 s** | 33.0 (两阶段合计) | 4.94 s | 1,725.8 MB |

> \* **说明**：本地 6GB Profile 将 `max_frames` 限制为 16，因此 30s 视频在 `1.0 FPS` 与 `2.0 FPS` 下均被截断为 16 帧；云端 `--profile cloud`（`max_frames=64`）已完整拉开 `0.5 / 1.0 / 2.0 / 4.0 FPS` 差异（见第 1.4 节）。

---

## 3. 实验 E：跨数据集泛化评测（待外部数据集视频下载）

> **当前状态**：`ActivityNetParser` 与 `QVHighlightsParser` 已实现并通过单元测试；评测脚本与命令均已就绪，**但当前尚未获取 ActivityNet Captions 与 QVHighlights 的外部视频文件，指标严格标记为「待测」**。获取视频后可直接执行以下命令复现：

```bash
# ActivityNet Captions 跨数据集评测
python scripts/prepare_data.py --dataset activitynet --annotation data/annotations/activitynet_captions/val_1.json --split val_1 --videos-dir data/videos/activitynet_captions
python scripts/run_baseline.py --config configs/baseline.yaml --profile cloud --adapter checkpoints/grpo/cloud_iou_only/final/policy --manifest data/splits/activitynet_val_1.jsonl --output-dir experiments/generalization/activitynet_val1
python scripts/run_evaluation.py --predictions experiments/generalization/activitynet_val1/predictions_*.jsonl --output-dir experiments/generalization/activitynet_val1 --prefix anet_val1

# QVHighlights 跨数据集评测
python scripts/prepare_data.py --dataset qvhighlights --annotation data/annotations/qvhighlights/highlight_val_release.jsonl --split val --videos-dir data/videos/qvhighlights
python scripts/run_baseline.py --config configs/baseline.yaml --profile cloud --adapter checkpoints/grpo/cloud_iou_only/final/policy --manifest data/splits/qvhighlights_val.jsonl --output-dir experiments/generalization/qvhighlights_val
python scripts/run_evaluation.py --predictions experiments/generalization/qvhighlights_val/predictions_*.jsonl --output-dir experiments/generalization/qvhighlights_val --prefix qv_val
```
