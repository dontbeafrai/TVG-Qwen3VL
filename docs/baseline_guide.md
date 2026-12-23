# Baseline 原始模型运行与评测文档

## 1. 目标

在不更新任何模型参数的前提下，加载原始 `Qwen/Qwen3-VL-2B-Instruct`，输入完整视频与自然语言动作描述，验证模型零样本时间片段定位能力、JSON 输出合法率、耗时与显存占用。

## 2. 统一提示词与严格校验

核心实现：[src/models/prompt.py](../src/models/prompt.py)。
- 明确传入视频总时长（`duration`）；帧级时间戳由 Qwen3-VL 原生 `<t seconds>` 标记注入（通过虚拟毫秒时钟 `fps=1000` 与容器真实 PTS 对齐）。
- 解析函数 `parse_tvg_output()` 将输出严格划分为：`valid`、`json_error`、`missing_fields`、`non_numeric`、`reversed`、`zero_length`、`out_of_bounds`。
- `clamped_start/end` 仅用于诊断统计，绝不静默掩盖原始越界错误。

## 3. 运行命令

### 单视频快速冒烟（本地 6GB 4-bit）
```powershell
$env:PYTHONPATH = "E:\TVG-Qwen3VL"; $env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe scripts/run_baseline.py `
  --config configs/baseline.yaml `
  --profile local `
  --video data/videos/qwen_sample_baby.mp4 `
  --query "A baby is sitting and reading a book." `
  --gt-start 0.0 --gt-end 9.72
```

### 数据集批量评测（云端 RTX 4090 原生 BF16）
```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 python scripts/run_baseline.py \
  --config configs/baseline.yaml \
  --profile cloud \
  --manifest data/splits/charades_sta_test_eval300.jsonl \
  --output-dir experiments/cloud_4090/baseline_test300
```

### 生成多维评测报告与时间轴可视化
```bash
python scripts/run_evaluation.py \
  --predictions experiments/cloud_4090/baseline_test300/predictions_*.jsonl \
  --output-dir experiments/cloud_4090/baseline_test300 \
  --prefix baseline
```

## 4. 输出产物

每次运行自动保存：
- `effective_config.yaml`（本次生效的完整配置快照）
- `predictions_<timestamp>.jsonl`（每条样本的 prompt、原始文本、解析结果、真实 PTS 时间戳、tIoU、耗时与峰值显存）
- `summary_<timestamp>.json`（整体指标汇总）
