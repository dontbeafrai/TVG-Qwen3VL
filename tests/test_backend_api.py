"""FastAPI integration tests (health, models, upload validation, streaming, experiments)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.database.session import init_db
from backend.main import app


def test_health_and_models():
    init_db()
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "system" in body

        rm = client.get("/api/models")
        assert rm.status_code == 200
        models = rm.json()
        assert any(m["key"] == "baseline" and m["available"] for m in models)


def test_experiments_endpoints():
    with TestClient(app) as client:
        r1 = client.get("/api/experiments")
        assert r1.status_code == 200
        assert "experiments" in r1.json()
        r2 = client.get("/api/experiments/compare")
        assert r2.status_code == 200
        assert "rows" in r2.json()


def test_video_upload_reject_invalid_extension():
    with TestClient(app) as client:
        r = client.post("/api/video/upload", files={"file": ("bad.txt", b"hello", "text/plain")})
        assert r.status_code == 400


def test_video_upload_and_stream_real_video():
    sample = Path("data/videos/qwen_sample_baby.mp4")
    assert sample.exists(), "Sample video missing"
    with TestClient(app) as client:
        with sample.open("rb") as f:
            r = client.post("/api/video/upload", files={"file": ("baby.mp4", f, "video/mp4")})
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["duration"] > 5.0
        assert data["width"] > 0 and data["height"] > 0

        rs = client.get(data["stream_url"], headers={"Range": "bytes=0-1023"})
        assert rs.status_code == 206
        assert len(rs.content) == 1024

        # Validate missing task returns 404
        assert client.get("/api/tvg/result/nonexistent").status_code == 404
        assert client.get("/api/tvg/history").status_code == 200
