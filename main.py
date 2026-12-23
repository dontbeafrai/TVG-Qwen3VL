"""Root entrypoint exposing the TVG-Qwen3VL FastAPI app explicitly.

Ensures PyCharm's static FastAPI detector, `fastapi dev main.py`,
`uvicorn main:app`, `python main.py`, and `uvicorn backend.main:app`
all work and serve every `/api/*` endpoint.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Default to offline local model loading if not explicitly overridden by user env
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from backend.main import configure_app, lifespan  # noqa: E402

app = FastAPI(
    title="TVG-Qwen3VL API",
    description="Fine-grained Temporal Video Grounding backend powered by Qwen3-VL-2B-Instruct.",
    version="1.0.0",
    lifespan=lifespan,
)
configure_app(app)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000)
