# 数据集准备与官方划分说明

本项目支持三个公开 Temporal Video Grounding 数据集，全部遵循官方划分、禁止视频泄漏。

## 1. Charades-STA（主训练与主评测数据集）

- **标注来源**：[jiyanggao/TALL](https://github.com/jiyanggao/TALL) 或 Hugging Face 镜像（如 `yeliudev/VideoMind-Dataset`）
  - `data/annotations/charades_sta/charades_sta_train.txt`（~12,408 条）
  - `data/annotations/charades_sta/charades_sta_test.txt`（~3,720 条）
- **原始格式**：`<video_id> <start_time> <end_time>##<query>`
- **视频来源**：AllenAI 官方 Charades 480p 视频压缩包（`Charades_v1_480.zip`，约 13 GB），解压至 `data/videos/charades_sta/<video_id>.mp4`。
- **预处理命令**：
  ```bash
  # 从官方 train 划分中按 video_id 切分 90% train / 10% val（严格不触碰官方 test）
  python scripts/prepare_data.py \
    --dataset charades_sta \
    --annotation data/annotations/charades_sta/charades_sta_train.txt \
    --split train \
    --videos-dir data/videos/charades_sta \
    --val-ratio 0.1

  # 官方 test 划分保持独立
  python scripts/prepare_data.py \
    --dataset charades_sta \
    --annotation data/annotations/charades_sta/charades_sta_test.txt \
    --split test \
    --videos-dir data/videos/charades_sta
  ```

## 2. ActivityNet Captions（长视频扩展与泛化测试）

- **标注来源**：官方 ActivityNet Captions (`train.json`, `val_1.json`, `val_2.json`)
- **放置路径**：`data/annotations/activitynet_captions/`；视频放置于 `data/videos/activitynet_captions/v_<id>.mp4`
- **原始格式**：`{video_id: {"duration": float, "timestamps": [[s, e], ...], "sentences": [...]}}`
- **预处理命令**：
  ```bash
  python scripts/prepare_data.py \
    --dataset activitynet \
    --annotation data/annotations/activitynet_captions/val_1.json \
    --split val_1 \
    --videos-dir data/videos/activitynet_captions
  ```
- **协议提示**：ActivityNet Captions 视频平均时长 ~120s，且 `val_1` 与 `val_2` 包含同一批视频的不同标注员描述，评测时必须分别汇报 `val_1` / `val_2`，不可混合。

## 3. QVHighlights（跨数据集泛化与高亮检索评测）

- **标注来源**：[jayleicn/moment_detr](https://github.com/jayleicn/moment_detr)（`highlight_train_release.jsonl`, `highlight_val_release.jsonl`, `highlight_test_release.jsonl`）
- **放置路径**：`data/annotations/qvhighlights/`；视频放置于 `data/videos/qvhighlights/<vid>.mp4`
- **协议提示**：QVHighlights 单条 Query 可能对应多个 `relevant_windows`。本项目的解析器将主窗口写入 `start`/`end`，并完整保留 `relevant_windows` 字段，以便分别汇报单窗口 tIoU 与官方多窗口 max-tIoU。官方 `test` 划分不含 Ground Truth，须加 `--allow-missing-gt`。

## 4. 无视频时先做标注审计

在视频尚未下载完成时，可附加 `--skip-video-check` 先验证标注解析与统计：

```bash
python scripts/prepare_data.py \
  --dataset charades_sta \
  --annotation data/annotations/charades_sta/charades_sta_train.txt \
  --split train \
  --skip-video-check \
  --val-ratio 0.1
```

> **注意**：`video_exists: false` 的记录不会被 `TVGDataset` 用于真实视频训练或推理。
