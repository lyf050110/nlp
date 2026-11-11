"""大文件分段并发下载（国内镜像单连接常限速，分段可显著提速）。

不引入额外依赖；支持重试、断点分片复用与失败降级。
"""
from __future__ import annotations

import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .utils import get_logger

log = get_logger()
UA = {"User-Agent": "Mozilla/5.0"}


def head_size(url: str, timeout: int = 30) -> int:
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        v = r.headers.get("Content-Length")
        if v:
            return int(v)
    # 有些 CDN 不给 HEAD，退回 Range 读 Content-Range
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        cr = r.headers.get("Content-Range", "")
        return int(cr.split("/")[-1]) if "/" in cr else 0


def _fetch_part(url: str, start: int, end: int, part: Path,
                timeout: int = 120, retries: int = 3) -> Path:
    if part.exists() and part.stat().st_size == end - start + 1:
        return part
    headers = {**UA, "Range": f"bytes={start}-{end}"}
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r, part.open("wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            if part.stat().st_size == end - start + 1:
                return part
            raise IOError(f"分片长度不符 {part.stat().st_size} != {end - start + 1}")
        except Exception as e:
            last = e
            part.unlink(missing_ok=True)
    raise RuntimeError(f"分片 {start}-{end} 下载失败: {last}")


def parallel_download(url: str, dest: Path, workers: int = 8,
                      total_size: int | None = None, parts_mb: float = 8.0) -> Path:
    """分段并发下载到 dest，返回 dest。已存在且大小一致则直接复用。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = total_size or head_size(url)
    if dest.exists() and (size == 0 or dest.stat().st_size == size):
        log.info(f"已存在完整文件，跳过下载：{dest.name}")
        return dest
    if not size:
        raise RuntimeError("无法获取文件大小")

    span = int(parts_mb * 1024 * 1024)
    ranges = [(s, min(s + span - 1, size - 1)) for s in range(0, size, span)]
    tmp = dest.parent / (dest.name + ".parts")
    tmp.mkdir(exist_ok=True)
    part_files = [tmp / f"{i:04d}.part" for i in range(len(ranges))]
    log.info(f"分段下载 {dest.name}: {size / 1024 / 1024:.1f} MB / {len(ranges)} 段 / {workers} 并发")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_part, url, s, e, p): i
                for i, ((s, e), p) in enumerate(zip(ranges, part_files))}
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % max(1, len(ranges) // 8) == 0:
                log.info(f"  已完成 {done}/{len(ranges)} 段")

    with dest.open("wb") as out:
        for p in part_files:
            with p.open("rb") as src:
                shutil.copyfileobj(src, out, length=1 << 20)
    if dest.stat().st_size != size:
        raise RuntimeError(f"合并后大小不符：{dest.stat().st_size} != {size}")
    # 分片保留，供断点续传复用（_fetch_part 会跳过长度正确的分片）。
    # 需要清理时用户可自行删除 .parts 目录；这里不做批量删除，避免误删风险。
    log.info(f"下载完成: {dest}（分片保留在 {tmp.name}/，可用于断点续传）")
    return dest
