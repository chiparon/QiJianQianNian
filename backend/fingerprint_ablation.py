"""形制指纹的消融实验：比较几种轮廓处理策略对检索命中率的影响。

只在开发期跑，用来确定默认参数；结论写进 docs，线上不依赖本脚本。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from app.fingerprint import FingerprintIndex
from app.front_surface import FrontSurface
from app.morphology import measure_profile
from app.uncertainty import compute_coarse_shape

ROOT = Path(__file__).resolve().parent
CACHE = Path(__file__).resolve().parent / "_profile_cache.json"


def collect_profiles():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    items = json.loads((ROOT / "data" / "artifacts.json").read_text(encoding="utf-8"))
    out = {}
    for item in items:
        path = ROOT / "data" / "images" / f"{item['id']}.jpg"
        if not path.is_file():
            continue
        with Image.open(path) as image:
            surface = FrontSurface(image)
        mesh = surface.build_mesh()
        out[item["id"]] = {
            "name": item["name"],
            "category": item["category"],
            "dynasty": item.get("dynastyName", ""),
            "catalog": item["shape"],
            "photo": compute_coarse_shape(mesh),
        }
    CACHE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def transform(shape, sigma=0.0, robust=1.0):
    points = np.asarray(shape, dtype=float)
    points = points[np.argsort(points[:, 1])]
    radius, height = points[:, 0].copy(), points[:, 1]
    if sigma > 0:
        radius = gaussian_filter1d(radius, sigma)
    if robust < 1.0:
        # 用分位数代替最大值做归一，避免耳、流把「最大腹径」撑大。
        cap = float(np.quantile(radius, robust))
        radius = np.minimum(radius, cap)
    return np.column_stack([radius, height]).tolist()


def evaluate(profiles, source, sigma, robust):
    from app.fingerprint import fingerprint

    entries = []
    for key, item in profiles.items():
        shape = transform(item[source], sigma, robust)
        entries.append({
            "id": key, "name": item["name"], "category": item["category"],
            "dynasty": item["dynasty"], "fingerprint": fingerprint({"shape": shape}),
        })
    result = FingerprintIndex(entries).leave_one_out("category")
    return result["top1"], result["top3"]


def main():
    profiles = collect_profiles()
    print(f"{'来源':<8}{'平滑σ':>7}{'分位归一':>10}{'Top-1':>9}{'Top-3':>9}")
    for source in ("catalog", "photo"):
        for sigma in (0.0, 1.0, 2.0):
            for robust in (1.0, 0.98, 0.95):
                top1, top3 = evaluate(profiles, source, sigma, robust)
                print(f"{source:<8}{sigma:>7.1f}{robust:>10.2f}{top1:>9.1%}{top3:>9.1%}")


if __name__ == "__main__":
    main()