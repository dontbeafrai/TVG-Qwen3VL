# 项目答辩大纲与常见技术问题（含参考答案）

## 一、答辩 PPT 建议结构（12 页）

1. **封面**：基于 Qwen3-VL 的细粒度视频时间片段定位方法研究与系统实现（TVG-Qwen3VL）
2. **研究背景与任务定义**：TVG 输入/输出示例、tIoU 与 Recall@k 定义、核心难点（边界模糊、长视频冗余、零样本起止偏置）
3. **技术选型与架构总览**：为什么选择 Qwen3-VL-2B-Instruct + M-RoPE + LoRA + SFT + GRPO
4. **数据处理与时间戳对齐**：三大公开数据集统一格式、防泄漏视频级划分、PyAV 真实 PTS 与虚拟毫秒时钟
5. **Baseline 诊断与发现**：实测零样本模型易塌缩到 `[0, 1]`/`[0, 2]` 的起止偏置现象
6. **LoRA 参数高效微调**：冻结 ViT/Projector/主干，仅微调语言层 112 个 `q/k/v/o_proj`
7. **多模态 SFT 监督训练**：真实视频张量输入、Answer-Only Token Mask、断点续训
8. **GRPO 强化学习与奖励设计**：为什么交叉熵不直接优化 tIoU、复合奖励设计、双适配器低显存 KL
9. **动态粗到细抽帧研究**：零 GT 泄漏的两阶段采样与 Token/显存权衡
10. **实验设计与实测结果**：本地 6GB 真实运行结果 + 云端 24GB 全量实验矩阵规划
11. **Web 可视化系统演示**：Vue 3 + FastAPI 实时上传、异步推理、时间轴点击跳转与实验看板
12. **总结、局限性与后续工作**：本地/云端协同、长视频扩展与多数据集跨协议泛化

## 二、常见复试/答辩技术问题

### Q1：为什么 SFT 之后还需要 GRPO？SFT 的局限是什么？
SFT 使用 Token 级交叉熵损失（Cross-Entropy），只惩罚预测数字 Token 与标准答案的逐字符差异，**无法直接感知 tIoU 这一连续区间指标**（例如把 `12.0` 错预测为 `13.0` 与错预测为 `92.0` 在部分 Token 上惩罚相近，但 tIoU 差距巨大）。GRPO 以可验证的区间级奖励（tIoU + 边界误差 + 格式与合法性）直接优化策略，通过组内相对优势拉高高 tIoU 候选的概率、压低低 tIoU 与非法格式输出的概率。

### Q2：为什么本项目要冻结视觉编码器与投影层，仅对语言注意力层加 LoRA？
1. Qwen3-VL 视觉编码器在大规模图文/视频预训练中已具备强视觉语义表征；在 6–24GB 显存与中等规模 TVG 数据集上微调 ViT 极易过拟合且显存开销剧增。
2. 细粒度时间定位核心瓶颈在于“理解时间标记 `<t seconds>` 与 Query 语义对齐，并准确输出 JSON 区间”，这主要发生在语言解码器的注意力层（`q/k/v/o_proj`）。
3. 通过动态验证模块名并显式冻结 ViT/Projector/主干，可训练参数占比 <1%，显著提升训练稳定性与显存效率。

### Q3：GRPO 如何避免维护两份完整的 2B 模型导致显存翻倍？
本项目在 [src/training/train_grpo.py](../src/training/train_grpo.py) 中利用 PEFT 多适配器机制：只加载一份基座权重，同时挂载 `"policy"`（可训练）与 `"ref"`（冻结的 SFT LoRA 副本）两个轻量适配器。计算参考策略 log-prob 时仅需切换 `model.set_adapter("ref")`，额外显存开销仅约数十 MB。

### Q4：为什么不能直接把抽帧序号当作真实时间戳？
源视频可能存在可变帧率（VFR）或非整数 FPS（如 29.97 FPS），且长视频有 `max_frames` 上限。本项目使用 PyAV 读取容器真实 `PTS * time_base`，再以虚拟毫秒时钟（`fps=1000`, `frames_indices=round(pts*1000)`）传给 Qwen3-VL Processor，保证模型看到的 `<t seconds>` 与真实播放时间严格对齐。

### Q5：动态抽帧如何保证没有数据泄漏？
[src/models/dynamic_sampler.py](../src/models/dynamic_sampler.py) 中显式设置 `allow_gt_proposal=False`（若为 True 直接抛出 `ValueError`）。第一阶段粗定位仅输入视频低频帧与自然语言 Query，完全不读取 Ground Truth；第二阶段仅围绕**模型自己预测的候选窗口**加 padding 加密抽帧，并受限于 `max_total_frames` 预算。
