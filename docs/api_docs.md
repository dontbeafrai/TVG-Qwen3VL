# FastAPI 后端接口文档

基础地址：`http://127.0.0.1:8000`（交互式 Swagger 文档：`/docs`）

## 1. 健康检查与模型清单

- **`GET /api/health`**
  - 返回服务状态、数据库连接状态、当前已加载模型键名、GPU/VRAM/RAM/磁盘实测信息。
- **`GET /api/models`**
  - 自动扫描 `checkpoints/sft/*` 与 `checkpoints/grpo/*` 下的真实 LoRA 权重，返回 `baseline` 及所有可用微调模型。

## 2. 视频上传与流式播放

- **`POST /api/video/upload`**
  - `multipart/form-data`，字段 `file`（支持 `.mp4/.avi/.mov/.mkv/.webm/.m4v`，默认上限 500MB）。
  - 执行安全扩展名校验、UUID 存储与 PyAV 损坏检测，写入数据库 `videos` 表。
  - 返回：`video_id`、`duration`、`fps`、`width`、`height`、`total_frames`、`codec`、`stream_url`。
- **`GET /api/video/{video_id}/stream`**
  - 支持 HTTP `Range` (`206 Partial Content`) 分段播放，供 HTML5 `<video>` 无缝拖动与时间轴点击跳转。

## 3. 时间定位异步推理与历史记录

- **`POST /api/tvg/predict`**
  - 请求体 JSON：
    ```json
    {
      "video_id": "a1b2c3d4e5f6",
      "query": "A person opens the door.",
      "model_key": "baseline",
      "sampling_mode": "fixed",
      "fps": 1.0,
      "gt_start": 5.0,
      "gt_end": 12.0
    }
    ```
  - 立即返回 `task_id` 与初始状态 `pending`，后台单线程 GPU 队列异步执行真实 Qwen3-VL 推理（切换模型时自动卸载旧模型释放显存）。
- **`GET /api/tvg/result/{task_id}`**
  - 查询任务状态（`pending` / `running` / `completed` / `failed`）与预测区间、tIoU、合法性、原始输出、采样时间戳、耗时、峰值显存。
- **`GET /api/tvg/history?limit=30`**
  - 查询历史推理记录。

## 4. 实验指标查询

- **`GET /api/experiments`**
  - 扫描 `experiments/` 下的真实实验汇总与报告 JSON 文件。
- **`GET /api/experiments/compare`**
  - 返回可供 ECharts 直接渲染的跨模型/跨策略对比表格（严格来自磁盘真实文件）。
