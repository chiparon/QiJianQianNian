"""形制指纹的构建与验证：跑一遍就能看到真实的检索命中率。

用法：
    python fingerprint_eval.py            # 馆藏轮廓，留一验证
    python fingerprint_eval.py --photo    # 改用照片轮廓（测量轨口径），更贴近真实使用
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from app.fingerprint import FingerprintIndex, fingerprint

ROOT = Path(__file__).resolve().parent


def load_catalog():
    return json.loads((ROOT / "data" / "artifacts.json").read_text(encoding="utf-8"))


def photo_fingerprints(items):
    """按照片轮廓提取指纹，与测量轨实际输出同源。"""
    from PIL import Image
    from app.front_surface import FrontSurface
    from app.morphology import measure_profile
    from app.uncertainty import compute_coarse_shape

    out = {}
    for item in items:
        path = ROOT / "data" / "images" / f"{item['id']}.jpg"
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                surface = FrontSurface(image)
            measurement = measure_profile(compute_coarse_shape(surface.build_mesh()))
            out[item["id"]] = fingerprint(measurement)
        except (ValueError, OSError) as exc:
            print(f"跳过 {item['id']}：{exc}")
    return out


def entries_from_catalog(items, with_photo=True):
    photos = photo_fingerprints(items) if with_photo else {}
    entries = []
    for item in items:
        try:
            fp = fingerprint({"shape": item["shape"]})
        except ValueError as exc:
            print(f"跳过 {item['id']}：{exc}")
            continue
        entry = {
            "id": item["id"],
            "name": item["name"],
            "category": item["category"],
            "dynasty": item.get("dynastyName", ""),
            "fingerprint": fp,
        }
        if item["id"] in photos:
            entry["variants"] = {"photo": photos[item["id"]]}
        entries.append(entry)
    return entries


def report(index: FingerprintIndex, label: str):
    print(f"\n=== {label}：{len(index.entries)} 件 ===")
    has_photo = any(e.get("variants", {}).get("photo") for e in index.entries)
    for source in (["catalog", "photo"] if has_photo else ["catalog"]):
        for learned in (False, True):
            tag = "Fisher 学习权重" if learned else "固定分组权重"
            result = index.leave_one_out("category", learned=learned, query_source=source)
            print(f"[{tag}] 查询={source:<7} 器型 Top-1 {result['top1']:.1%}  "
                  f"Top-3 {result['top3']:.1%}  Top-5 {result['top5']:.1%}")
    dynasty = index.leave_one_out("dynasty")
    print(f"[Fisher 学习权重] 朝代 Top-1 {dynasty['top1']:.1%}  "
          f"Top-3 {dynasty['top3']:.1%}  Top-5 {dynasty['top5']:.1%}")
    result = index.leave_one_out("category", query_source="photo" if has_photo else "catalog")
    print(f"\n逐件（器型留一，查询={'照片轮廓' if has_photo else '馆藏轮廓'}）：")
    print(f"{'id':<14}{'名称':<22}{'真实':<6}{'最近':<6}{'相似度':>8}  命中")
    for row in result["details"]:
        ok = "✓" if row["top1"] == row["truth"] else "✗"
        print(f"{row['id']:<14}{row['name'][:20]:<22}{row['truth']:<6}"
              f"{str(row['top1']):<6}{row['similarity']:>8.3f}  {ok}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog-only", action="store_true", help="只用馆藏轮廓，不建照片表征")
    parser.add_argument("--save", action="store_true", help="把指纹写入 data/fingerprints.json")
    args = parser.parse_args()

    items = load_catalog()
    entries = entries_from_catalog(items, with_photo=not args.catalog_only)
    result = report(FingerprintIndex(entries), "双表征索引" if not args.catalog_only else "馆藏轮廓")

    if args.save:
        target = ROOT / "data" / "fingerprints.json"
        target.write_text(
            json.dumps({e["id"]: e for e in entries}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"\n已写入 {target}（{target.stat().st_size} 字节）")
    return result


if __name__ == "__main__":
    main()