"""重建质量评分的横向评测：同一批照片跑各引擎，输出可引用的对照表。

用法：
    python quality_eval.py                        # 只跑测量轨（纯 CPU，约 20 秒）
    python quality_eval.py --limit 5 --engines triposr,hunyuan
    python quality_eval.py --save                 # 结果写 data/quality_scores.json

口径说明（写进报告，别只报好看的数）：
    测量轨的网格本就由照片掩膜生成，轮廓保真对它天然有利，接近 1 属构造性结果；
    跨引擎比较时，这一项主要用来看生成轨偏离照片轮廓多少。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from app.front_surface import FrontSurface
from app.quality import ITEM_LABELS, WEIGHTS, quality_report
from app.uncertainty import normalize_mesh, reduce_faces, vertex_uncertainty

ROOT = Path(__file__).resolve().parent
ITEM_KEYS = ("structure", "silhouette", "texture", "evidence", "economy")


def load_items(limit=None):
    items = json.loads((ROOT / "data" / "artifacts.json").read_text(encoding="utf-8"))
    return items[:limit] if limit else items


def build(item, engine, image_bytes):
    """返回 (待评网格, 引擎实际名)。测量轨走 CPU，其余走引擎注册表。"""
    if engine == "silhouette":
        with Image.open(ROOT / "data" / "images" / f"{item['id']}.jpg") as image:
            surface = FrontSurface(image)
        mesh = reduce_faces(normalize_mesh(surface.build_mesh()))
        return surface.texture(mesh.copy()), "silhouette"
    from app import reconstruction_engine
    from app.photo_surface import apply_photo_texture, photo_surface

    mesh, actual = reconstruction_engine.reconstruct(image_bytes, lambda *a, **k: None, engine=engine)
    mesh = reduce_faces(normalize_mesh(mesh))
    # 与线上通用路径一致：生成轨的纹理由照片投影贴上，评分对象必须是贴图后的成品。
    import io

    with Image.open(io.BytesIO(image_bytes)) as image:
        _, atlas, _ = photo_surface(image)
    return apply_photo_texture(mesh, atlas), actual


def score(item, engine, image_bytes):
    with Image.open(ROOT / "data" / "images" / f"{item['id']}.jpg") as image:
        surface = FrontSurface(image)
    started = time.time()
    mesh, actual = build(item, engine, image_bytes)
    report = quality_report(
        mesh,
        mask=surface.mask,
        silhouette_width=surface.width,
        uncertainty=vertex_uncertainty(mesh),
        engine=actual,
    )
    report["elapsedMs"] = int((time.time() - started) * 1000)
    report["faces"] = int(len(mesh.faces))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--engines", default="silhouette",
                        help="逗号分隔，如 silhouette,triposr,hunyuan")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    items = load_items(args.limit)
    rows = []
    header = f"{'引擎':<11}{'id':<14}{'名称':<20}{'总分':>7}" + "".join(
        f"{ITEM_LABELS[k][0]:>7}" for k in ITEM_KEYS) + f"{'面数':>9}{'耗时ms':>9}"
    print(header)
    for engine in engines:
        for item in items:
            path = ROOT / "data" / "images" / f"{item['id']}.jpg"
            try:
                report = score(item, engine, path.read_bytes())
            except Exception as exc:  # 引擎未就绪、显存不足等，逐件跳过不中断整轮
                print(f"{engine:<11}{item['id']:<14}跳过：{str(exc)[:70]}")
                continue
            parts = report["items"]
            print(f"{engine:<11}{item['id']:<14}{item['name'][:18]:<20}{report['score']:>7.1f}"
                  + "".join(f"{parts[k]['score']:>7.1f}" for k in ITEM_KEYS)
                  + f"{report['faces']:>9}{report['elapsedMs']:>9}")
            rows.append({"id": item["id"], "name": item["name"], "engine": engine, **report})

    print()
    for engine in engines:
        group = [r for r in rows if r["engine"] == engine]
        if not group:
            continue
        print(f"[{engine}] 样本 {len(group)} 件 · 平均总分 "
              f"{statistics.mean(r['score'] for r in group):.1f}"
              f" · 中位 {statistics.median(r['score'] for r in group):.1f}")
        for key in ITEM_KEYS:
            values = [r["items"][key]["score"] for r in group]
            print(f"  {ITEM_LABELS[key][0]:<6} 均值 {statistics.mean(values):>5.1f}  最低 {min(values):>5.1f}")
        ious = [r["items"]["silhouette"]["detail"].get("iou", 0) for r in group]
        faces = [r["faces"] for r in group]
        print(f"  轮廓 IoU 均值 {statistics.mean(ious):.4f}  最低 {min(ious):.4f}"
              f" · 面数中位 {int(statistics.median(faces)):,}"
              f" · 单件耗时中位 {int(statistics.median(r['elapsedMs'] for r in group)):,}ms")
        print()

    if args.save and rows:
        target = ROOT / "data" / "quality_scores.json"
        # 增量合并：生成轨跑得慢，允许分批补跑而不冲掉已有引擎的结果。
        merged: dict[tuple[str, str], dict] = {}
        if target.exists():
            try:
                for old in json.loads(target.read_text(encoding="utf-8")).get("rows", []):
                    merged[(old["engine"], old["id"])] = old
            except ValueError:
                pass
        for row in rows:
            merged[(row["engine"], row["id"])] = row
        all_rows = list(merged.values())
        payload = {
            "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "engines": sorted({r["engine"] for r in all_rows}),
            "weights": WEIGHTS,
            "caveat": "测量轨网格由照片掩膜生成，其轮廓保真属构造性优势，跨轨比较应以生成轨为主要观察对象。",
            "rows": all_rows,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已写入 {target}（累计 {len(all_rows)} 条，引擎 {payload['engines']}）")


if __name__ == "__main__":
    main()