"""Explicitly selected private DGX endpoint over a loopback SSH tunnel."""
import os
from pathlib import Path

import httpx


def endpoint():
    return os.getenv("QJQN_DGX_URL", "").rstrip("/")


def is_available():
    if not endpoint():
        return False
    try:
        response = httpx.get(endpoint() + "/health", timeout=1.5, trust_env=False)
        return response.is_success and response.json().get("ready") is True
    except (ValueError, httpx.HTTPError):
        return False


def reconstruct_to(path: Path, front, views, progress):
    if not views:
        raise ValueError("DGX 多视角重建需要正面和至少一张侧面或背面照片")
    images = {"front": front, **views}
    files = {k: (k + ".png", v, "image/png") for k, v in images.items()}
    progress("DGX 正在生成多视角几何和 PBR 材质", 5)
    from .external_model import MAX_UPLOAD_BYTES
    with httpx.Client(timeout=httpx.Timeout(3600, connect=10), trust_env=False) as client:
        with client.stream("POST", endpoint() + "/generate", files=files) as response:
            if not response.is_success:
                raise RuntimeError(f"DGX {response.status_code}: {response.read()[:500].decode(errors='replace')}")
            total = 0
            with path.open("wb") as out:
                for block in response.iter_bytes():
                    total += len(block)
                    if total > MAX_UPLOAD_BYTES:
                        raise ValueError("DGX 模型超出工作台导入上限")
                    out.write(block)
    progress("接收 DGX 材质模型", 75)
