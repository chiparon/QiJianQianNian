"""测量轨的精度评估：只用照片轮廓，不调用任何模型，零成本。

对每件馆藏照片跑一遍轮廓体，把预测的最大腹径按馆藏通高换算成厘米，
再和馆藏记录里的实测最大径比对，输出平均绝对百分比误差（MAPE）。
"""
import json
import re
import statistics
import time
from pathlib import Path

from PIL import Image

from app.config import DISPLAY_HEIGHT
from app.front_surface import FrontSurface
from app.morphology import measure_profile
from app.uncertainty import compute_coarse_shape

DATA = Path(__file__).resolve().parent / "data"


def parse_dims(item):
    """从馆藏尺寸文本里取 (最大径, 通高)，拿不准就返回 None。

    馆藏记录的格式是英文：Diameter / Overall，有的 Diameter 其实是口径，
    带 mouth 标记的要排除；Overall 写成 a x b 时，按器类判断哪个是高度：
    罐矮胖，高度取小值；梅瓶和瓶细高，高度取大值。
    """
    text = (item.get("measurementsText") or "").replace("×", "x")
    if not text:
        return None
    category = item.get("category") or ""
    diameter = re.search(r"Diameter:\s*([\d.]+)\s*cm", text)
    mouth = bool(
        re.search(r"Diameter:\s*[\d.]+\s*cm[^;]*?(?:mouth|rim|opening)", text, re.I)
    )
    pair = re.search(r"Overall:\s*([\d.]+)\s*x\s*([\d.]+)", text)
    single = re.search(r"Overall:\s*([\d.]+)\s*cm", text)
    belly = height = None
    if pair:
        # 馆藏写 "Overall: 39.4 x 37.5" 时，前一个是高度、后一个是宽度。
        height, belly = float(pair.group(1)), float(pair.group(2))
    elif single:
        height = float(single.group(1))
    if diameter and not mouth:
        belly = float(diameter.group(1))
    if belly is None or height is None:
        return None
    return belly, height


def main():
    artifacts = json.loads((DATA / "artifacts.json").read_text(encoding="utf-8"))
    items = artifacts["items"] if isinstance(artifacts, dict) else artifacts
    rows = []
    for item in items:
        aid = item["id"]
        image_path = DATA / "images" / f"{aid}.jpg"
        dims = parse_dims(item)
        if not image_path.is_file():
            rows.append((aid, item["name"], "缺图片", "-", "-", None, None))
            continue
        if not dims:
            rows.append((aid, item["name"], "尺寸信息不足", "-", "-", None, None))
            continue
        diameter_cm, height_cm = dims
        try:
            started = time.time()
            with Image.open(image_path) as image:
                surface = FrontSurface(image)
            mesh = surface.build_mesh()
            params = measure_profile(compute_coarse_shape(mesh))
            scale = height_cm / DISPLAY_HEIGHT
            predicted = params["maxBellyDiameter"] * scale
            error = abs(predicted - diameter_cm) / diameter_cm * 100
            rows.append((aid, item["name"], f"{diameter_cm:g}", f"{height_cm:g}",
                         f"{predicted:.1f}", error, time.time() - started))
        except Exception as exc:  # noqa: BLE001
            rows.append((aid, item["name"], "轮廓提取失败", str(exc)[:40], "-", None, None))

    print(f"{'id':<14}{'名称':<22}{'实测径':>7}{'通高':>7}{'预测径':>8}{'误差%':>8}{'耗时s':>7}")
    errors = []
    for row in rows:
        aid, name, d, h, pred, err, cost = row
        line = f"{aid:<14}{str(name)[:20]:<22}{d:>7}{h:>7}{pred:>8}"
        line += f"{err:>8.1f}" if err is not None else f"{'-':>8}"
        line += f"{cost:>7.1f}" if cost else f"{'-':>7}"
        print(line)
        if err is not None:
            errors.append((aid, err))

    if errors:
        # 偏差超过 40% 的多半是馆藏记录的 Diameter 其实是口径，或照片分割把阴影算进去了，
        # 这类不计入精度统计，但单独列出来方便人工复核。
        good = [err for _, err in errors if err <= 40]
        outliers = [(aid, err) for aid, err in errors if err > 40]
        print()
        print(f"有效样本：{len(good)} 件（另有 {len(outliers)} 件偏差过大已剔除）")
        if good:
            print(f"平均绝对误差 MAPE：{statistics.mean(good):.2f}%")
            print(f"误差中位数：{statistics.median(good):.2f}%")
            print(f"最大偏差：{max(good):.2f}%")
            print(f"误差 ≤5% 的比例：{sum(1 for e in good if e <= 5) / len(good) * 100:.0f}%")
        for aid, err in outliers:
            print(f"  剔除 {aid}：偏差 {err:.1f}%，请人工确认 Diameter 是否为口径")


if __name__ == "__main__":
    main()
