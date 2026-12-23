# Web 系统部署文档（FastAPI + Vue 3 + SQLite/MySQL）

## 1. 服务架构

- **后端**：FastAPI + SQLAlchemy 2.x + PyTorch（[backend/main.py](../backend/main.py)，根 [main.py](../main.py) 同步导出 `app`）
- **模型调度**：[backend/services/model_registry.py](../backend/services/model_registry.py) 自动发现 `baseline` 与 `checkpoints/sft/*`、`checkpoints/grpo/*` 下的全部 LoRA 权重；采用单槽懒加载策略，切换模型时自动卸载旧模型并调用 `cleanup_memory()`，确保 6GB 显卡不会爆显存。
- **异步推理**：[backend/services/task_runner.py](../backend/services/task_runner.py) 使用单线程 GPU 工作池执行长视频异步推理，前端轮询 `GET /api/tvg/result/{task_id}` 获取实时状态与结果。
- **前端**：Vue 3 + Vite 5 + TypeScript + Element Plus + ECharts + Axios（[frontend/](../frontend/)）。

## 2. 数据库配置（SQLite / MySQL）

复制 `.env.example` 为 `.env`：
- **本地零配置（默认）**：`DATABASE_URL=sqlite:///data/tvg_web.db`
- **MySQL 8.0 生产模式**：先执行建库脚本 [backend/database/init_mysql.sql](../backend/database/init_mysql.sql)，再设置：
  ```bash
  export DATABASE_URL="mysql+pymysql://root:YOUR_PASSWORD@127.0.0.1:3306/tvg_qwen3vl?charset=utf8mb4"
  ```

## 3. 启动步骤

### 后端启动（推荐始终使用项目 `.venv`）
```powershell
$env:PYTHONPATH = "E:\TVG-Qwen3VL"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
（如需开启热重载调试，可附加 `--reload`；PyCharm 默认 `uvicorn main:app` 同样可用。）

### 前端开发模式
```bash
cd frontend
npm install
npm run dev
# 访问 http://127.0.0.1:5173（/api 自动代理至 127.0.0.1:8000，已配置 600s 大视频上传超时）
```

### 前端生产构建与托管
```bash
cd frontend
npm run build
# 产出 frontend/dist/，可直接由 Nginx 托管并将 /api/ 反向代理至 FastAPI:8000
```

## 4. 常见部署问题

1. **上传视频报 `404`**：确认运行的是新版 [main.py](../main.py) 或 `backend.main:app`，而不是旧模板。
2. **Vite 代理报 `write ECONNRESET`**：已配置 `timeout: 600000` 与 `Connection: close`，确保后端进程未在上传途中崩溃或重启。
3. **显存不足**：在本地 6GB 环境设置 `TVG_PROFILE=local`（默认 4-bit NF4）；24GB 云端环境设置 `TVG_PROFILE=cloud`（原生 BF16）。
