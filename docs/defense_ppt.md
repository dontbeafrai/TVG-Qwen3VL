# 毕业设计 / 课题答辩 PPT 内容脚本（12 页）

## 第 1 页：封面
- **主标题**：基于 Qwen3-VL 的细粒度视频时间片段定位方法研究与系统实现
- **副标题**：Fine-grained Temporal Video Grounding with Qwen3-VL via Parameter-Efficient Fine-tuning and Reinforcement Learning
- **关键词**：Qwen3-VL-2B · LoRA SFT · GRPO 强化学习 · 动态粗到细抽帧 · Vue 3 + FastAPI

## 第 2 页：研究背景与任务定义
- 任务输入：未经裁剪的完整视频 + 自然语言动作描述（Query）
- 任务输出：严格 JSON `{ "start_time": s, "end_time": e }`（单位：秒）
- 核心指标：tIoU、Mean tIoU、Recall@0.3 / 0.5 / 0.7、平均边界误差（MAE）
- 难点：长视频时间冗余、VFR 时间戳漂移、零样本起止偏置、交叉熵与 tIoU 目标错位

## 第 3 页：技术选型与整体架构
- 展示架构图：PyAV 解码（真实 PTS）→ 抽帧采样 → 虚拟毫秒时钟 → Qwen3-VL-2B（M-RoPE + DeepStack）→ LoRA SFT → GRPO → 评测可视化 → Web 系统
- 选型理由：2.1B 轻量高能力、原生视频理解与 `<t seconds>` 标记、支持 6GB 量化部署与 24GB BF16 训练

## 第 4 页：数据处理与时间戳对齐机制
- 三大公开数据集统一解析器：`CharadesParser` / `ActivityNetParser` / `QVHighlightsParser`
- 严格遵循官方划分与视频级零泄漏切分（Charades-STA 云端全量：train 9,775 / val 1,074 / test 3,244，视频交集为空）
- 创新工程点：虚拟毫秒时钟（`fps=1000, frames_indices=round(pts*1000)`）彻底消除 VFR 与非整数帧率漂移

## 第 5 页：Baseline 零样本诊断
- 展示零样本 Qwen3-VL-2B 的典型失败案例：起始区间塌缩偏置（频繁输出 `[0.0, 1.0]` / `[0.0, 2.0]`）
- 说明这正是引入参数高效微调与强化学习的直接实验动机

## 第 6 页：LoRA 参数高效微调
- 冻结 ViT（306M）、Projector（101M）和 LLM 主干（1.72B）
- 仅微调语言层 112 个 `q/k/v/o_proj`（`r=16, alpha=32`），可训练参数仅 **6.42M（BF16 占比 0.301%）**
- 动态模块验证 + 显式冻结断言 + 参数快照更新校验（224/224 张量）

## 第 7 页：多模态视频 SFT 训练
- 真正喂入视频张量 `pixel_values_videos` + `video_grid_thw`（拒绝纯文本假训练）
- Answer-Only Token Mask：仅对目标 JSON 与 `<|im_end|>` 计算交叉熵损失
- 工程完备性：梯度累积、BF16 混合精度、`rope_deltas` 缓存重置、断点续训、TensorBoard

## 第 8 页：GRPO 强化学习与复合奖励
- 针对“Token 级交叉熵 ≠ 区间级 tIoU”痛点，引入组相对策略优化（`G=4`）
- 复合奖励：`0.6*R_iou + 0.2*R_boundary + 0.1*R_format + 0.1*R_valid`，非法输出显式负罚 + 去重探索惩罚
- 双适配器低显存参考策略（`policy` + 冻结 `ref`），无需翻倍显存即可计算 Schulman KL 约束

## 第 9 页：零 GT 泄漏动态粗到细抽帧
- 两阶段流程：0.25 FPS 粗定位候选窗口 → 围绕预测窗口 2.0 FPS 局部加密 + 全局锚点合并（严格上限保护）
- 硬编码防泄漏校验：`allow_gt_proposal=False`

## 第 10 页：核心实验结果与分析
- **云端 RTX 4090 24GB 原生 BF16 全量实验（Charades-STA `test_eval300`，300 个独立测试视频）**：
  - **实验 A（主模型对比）**：Baseline `mIoU=0.2695 / R@0.5=24.00%` → 全量 LoRA SFT（9,775 样本 / 611 步）`mIoU=0.5315 / R@0.5=59.33% / R@0.7=37.33%` → + GRPO（`iou_only`）**`mIoU=0.5527 / R@0.3=80.67% / R@0.5=64.67% / R@0.7=38.33%`**（相对 Baseline **`+28.32 pp` mIoU、`+40.67 pp` R@0.5**）
  - **实验 C（奖励函数消融）**：`iou_only (0.5527)` > `iou_boundary (0.5504)` > `composite (0.5486)`（均显著超越 SFT `+1.71~+2.12 pp`；SFT 已达 100% 合法率后，纯 IoU 保持最锐利优势信号，而 `composite` 保证 100% 时间合法率）
  - **实验 B（抽帧频率与零 GT 动态抽帧，`n=60, max_frames=64`）**：`0.5/1.0/2.0/4.0 FPS` `mIoU=0.5024/0.5303/0.5252/0.5245`（`R@0.5` 升至 `63.33%`），零 GT `dynamic` 以 `52.53` 帧取得最高 **`mIoU=0.5351`**、`R@0.3=83.33%` 与最低边界误差 `3.323s`
  - **实验 D（细粒度拆解）**：短视频 `<=30s` 达 `mIoU=0.5938 / R@0.5=71.96%`；位移类动作 `walk/run/enter` 达 `mIoU=0.6585 / R@0.5=86.67%`
- **本地 RTX 3060 6GB 4-bit 验证（`n=30`）**：Baseline `0.1035` → SFT `0.3069` → GRPO `0.3781`；全部图表见 [experiment_report.md](experiment_report.md)

## 第 11 页：Web 可视化系统现场演示
- 演示流程：上传完整视频 → 选择模型（自动发现 Baseline / SFT / GRPO）→ 固定/动态抽帧切换 → 异步定位 → 点击时间轴预测区间直接跳转播放 → ECharts 实验对比看板与历史记录

## 第 12 页：总结、局限性与未来展望
- 总结：交付了完整科研算法工程 + 云端 RTX 4090 全量 BF16 权重（已同步本地） + 可交互 Web 系统 + **22/22** 自动化测试与复现文档
- 局限性与展望：多模态推理延迟优化（vLLM/投机解码）、更大规模视频指令微调、跨数据集（ActivityNet / QVHighlights）联合训练与评估
