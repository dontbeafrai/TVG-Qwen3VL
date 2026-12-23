"""Selectively extract Charades videos from the OFFICIAL AllenAI zip via HTTP Range (no 16 GB full download).

The official archive `Charades_v1_480.zip` supports byte-range requests, so Python's `zipfile`
can read its central directory and individual members through a seekable HTTP file object.

Examples:
  # All videos referenced by first N test videos (video-level, official test split only)
  python scripts/fetch_charades_videos.py --split test --max-videos 50
  # Train subset for local SFT smoke tests
  python scripts/fetch_charades_videos.py --split train --max-videos 40
  # Everything (cloud): prefer downloading the full zip there
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import random
import sys
import zipfile
from pathlib import Path

import requests

DEFAULT_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range requests with a small block cache."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url = url
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=30)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.block = block
        self.cache: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, min(self.size, base + offset))
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(8):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                if r.status_code == 206:
                    return r.content
            except requests.RequestException:
                pass
        raise IOError(f"Range fetch failed {start}-{end}")

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        if n > 4 * self.block:  # big sequential read: fetch directly
            data = self._get(self.pos, end)
        else:
            out = bytearray()
            p = self.pos
            while p <= end:
                b = p // self.block
                if b not in self.cache:
                    bs = b * self.block
                    self.cache[b] = self._get(bs, min(self.size, bs + self.block) - 1)
                    if len(self.cache) > 64:
                        self.cache.pop(next(iter(self.cache)))
                chunk = self.cache[b]
                off = p - b * self.block
                take = min(len(chunk) - off, end - p + 1)
                out += chunk[off:off + take]
                p += take
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def read_video_ids(ann_path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if "##" in line:
            vid = line.split()[0]
            if vid not in seen:
                seen.add(vid)
                ids.append(vid)
    return ids


def extract_one(url: str, member: zipfile.ZipInfo, out_path: Path) -> tuple[str, int]:
    if out_path.exists() and out_path.stat().st_size == member.file_size:
        return out_path.name, 0
    fh = HTTPRangeFile(url)
    with zipfile.ZipFile(fh) as zf, zf.open(member) as src:
        data = src.read()
    tmp = out_path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(out_path)
    return out_path.name, len(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--ann-dir", default="data/annotations/charades_sta")
    ap.add_argument("--out-dir", default="data/videos/charades_sta")
    ap.add_argument("--max-videos", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--url", default=DEFAULT_URL)
    args = ap.parse_args()

    vids = read_video_ids(Path(args.ann_dir) / f"charades_sta_{args.split}.txt")
    rng = random.Random(args.seed)
    rng.shuffle(vids)
    vids = vids[: args.max_videos] if args.max_videos > 0 else vids
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading central directory of {args.url} ...", flush=True)
    zf = zipfile.ZipFile(HTTPRangeFile(args.url))
    members = {Path(i.filename).stem: i for i in zf.infolist() if i.filename.endswith(".mp4")}
    print(f"Archive members: {len(members)} mp4 files", flush=True)

    todo = [(members[v], out_dir / f"{v}.mp4") for v in vids if v in members]
    missing = [v for v in vids if v not in members]
    total_mb = sum(m.file_size for m, _ in todo) / 1024**2
    print(f"Selected {len(todo)} videos ({total_mb:.1f} MB); missing in archive: {missing}", flush=True)

    done = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for name, n in ex.map(lambda t: extract_one(args.url, *t), todo):
            done += 1
            if done % 10 == 0 or done == len(todo):
                print(f"  [{done}/{len(todo)}] {name} ({n / 1024**2:.1f} MB)", flush=True)
    list_path = out_dir / f"_fetched_{args.split}.txt"
    existing = set(list_path.read_text().split()) if list_path.exists() else set()
    list_path.write_text("\n".join(sorted(existing | {p.stem for _, p in todo})))
    print("FETCH_COMPLETE", len(todo))


if __name__ == "__main__":
    sys.exit(main())
