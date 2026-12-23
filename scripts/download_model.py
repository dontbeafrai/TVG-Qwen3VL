"""Resumable multi-threaded downloader for Qwen3-VL-2B-Instruct (HTTP Range, chunked, verified by size).

Usage:
    python scripts/download_model.py --endpoint https://hf-mirror.com --workers 16
Output:
    data/models/Qwen3-VL-2B-Instruct/  (load via model.local_path in YAML)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import time
from pathlib import Path

import requests

FILES = [
    "config.json", "generation_config.json", "chat_template.json", "merges.txt",
    "preprocessor_config.json", "video_preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "model.safetensors",
]
CHUNK = 16 * 1024 * 1024


def fetch_range(url: str, part: Path, start: int, end: int, retries: int = 30) -> int:
    expected = end - start + 1
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have == expected:
            return expected
        if have > expected:
            part.unlink()
            have = 0
        try:
            r = requests.get(url, headers={"Range": f"bytes={start + have}-{end}"}, stream=True, timeout=30)
            if r.status_code != 206:
                raise RuntimeError(f"HTTP {r.status_code}")
            with part.open("ab") as f:
                for c in r.iter_content(262144):
                    f.write(c)
        except Exception as exc:  # noqa: BLE001
            time.sleep(min(2 + attempt, 15))
            print(f"  retry {part.name} ({exc})", flush=True)
    raise RuntimeError(f"Failed chunk {part.name}")


def download_file(endpoint: str, repo: str, name: str, out_dir: Path, workers: int) -> None:
    url = f"{endpoint}/{repo}/resolve/main/{name}"
    dst = out_dir / name
    head = requests.head(url, allow_redirects=True, timeout=30)
    total = int(head.headers.get("Content-Length", 0))
    if dst.exists() and total and dst.stat().st_size == total:
        print(f"[skip] {name} ({total} bytes)")
        return
    if total < CHUNK * 2:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        dst.write_bytes(r.content)
        print(f"[ok] {name} ({len(r.content)} bytes)")
        return

    parts_dir = out_dir / f".{name}.parts"
    parts_dir.mkdir(exist_ok=True)
    ranges = [(i, s, min(s + CHUNK, total) - 1) for i, s in enumerate(range(0, total, CHUNK))]
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_range, url, parts_dir / f"{i:05d}", s, e): i for i, s, e in ranges}
        for fut in cf.as_completed(futs):
            done += fut.result()
            if len(ranges) and futs[fut] % 8 == 0:
                mb = done / 1024**2
                print(f"  {name}: {mb:,.0f}/{total / 1024**2:,.0f} MB  {mb / max(time.time() - t0, 1e-6):.2f} MB/s", flush=True)
    with dst.open("wb") as f:
        for i, _, _ in ranges:
            f.write((parts_dir / f"{i:05d}").read_bytes())
    if dst.stat().st_size != total:
        raise RuntimeError(f"Size mismatch for {name}")
    for p in parts_dir.iterdir():
        p.unlink()
    parts_dir.rmdir()
    print(f"[ok] {name} ({total} bytes) in {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    ap.add_argument("--repo", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--out", default="data/models/Qwen3-VL-2B-Instruct")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download_file(args.endpoint, args.repo, name, out, args.workers)
    print("DOWNLOAD_COMPLETE", out.resolve())


if __name__ == "__main__":
    sys.exit(main())
