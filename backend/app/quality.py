"""重建质量评分：给「这次重建好不好」一个可复现的分数。

三轨（轮廓测量 / 视觉壳 / 扩散生成）用同一套指标，才能横向比较。
五项分量各自归一到 0–1，加权合成 0–100：

    结构完整  30%  水密、无退化面、法线一致 —— 能不能当几何用
    轮廓保真  30%  模型正投影与照片轮廓的 IoU —— 形状对不对
    纹理质量  15%  UV 三角形的面积拉伸 —— 贴图有没有被扯花
    证据充分  15%  可观测顶点占比 —— 有多少是看到的、多少是猜的
    网格经济  10%  面数是否落在合理区间 —— 能不能在手机上流畅转

每一项都给出原始数值和判定理由，不做「黑箱打分」。
"""
from __future__ import annotations

import numpy as np
import trimesh

WEIGHTS = {
    "structure": 0.30,
    "silhouette": 0.30,
    "texture": 0.15,
    "evidence": 0.15,
    "economy": 0.10,
}

ITEM_LABELS = {
    "structure": ("结构完整", "水密性、退化面与法线一致性"),
    "silhouette": ("轮廓保真", "模型正投影与照片轮廓的交并比"),
    "texture": ("纹理质量", "贴图密度落在理想区间内的表面积占比"),
    "evidence": ("证据充分", "由照片直接观测到的表面占比"),
    "economy": ("网格经济", "面数是否适合实时浏览"),
}

# 面数经济区：低于下限细节不足，高于上限移动端吃力。
FACE_IDEAL = (20_000, 120_000)
FACE_HARD_MAX = 600_000


def structure_score(mesh: trimesh.Trimesh) -> tuple[float, dict]:
    faces = len(mesh.faces)
    if faces == 0:
        return 0.0, {"watertight": False, "degenerateRatio": 1.0, "note": "空网格"}
    area = mesh.area_faces
    degenerate = float((area <= 1e-12).mean())
    watertight = bool(mesh.is_watertight)
    winding = bool(mesh.is_winding_consistent)
    # 水密占一半，剩下按退化面与绕向一致性扣分。
    score = 0.5 * float(watertight) + 0.25 * float(winding) + 0.25 * (1.0 - min(degenerate * 20, 1.0))
    return float(np.clip(score, 0, 1)), {
        "watertight": watertight,
        "windingConsistent": winding,
        "degenerateRatio": round(degenerate, 5),
        "eulerNumber": int(mesh.euler_number),
    }


def silhouette_iou(mesh: trimesh.Trimesh, mask: np.ndarray, width: float) -> tuple[float, dict]:
    """把网格沿 Z 轴正投影成二值图，与照片分割掩膜算 IoU。

    只看形状对不对，与纹理、颜色无关；这是三轨都能算的公共指标。
    实现上在表面均匀采样再投到像素网格：闭合实体的投影区域必被表面覆盖，
    比逐三角形光栅化快两个数量级，细小空洞用一次形态学闭运算补上。
    """
    from PIL import Image
    from scipy.ndimage import binary_closing

    mask = np.asarray(mask, dtype=bool)
    height_px, width_px = mask.shape
    if height_px < 4 or width_px < 4 or width <= 1e-9:
        return 0.0, {"note": "照片轮廓不可用"}
    target_h = 256
    scale = target_h / height_px
    target_w = max(4, int(round(width_px * scale)))
    verts = np.asarray(mesh.vertices, dtype=float)
    low, high = verts.min(axis=0), verts.max(axis=0)
    span_y = max(high[1] - low[1], 1e-9)
    # 画布要装得下比参照更宽的网格：直接裁到参照框里会把「胖了一圈」剪成刚好合身，
    # IoU 反而看不出偏差。这里按实际横向跨度扩画布，参照居中放，超出部分照样计入并集。
    span_x = max(high[0] - low[0], 1e-9)
    canvas_w = max(target_w, int(np.ceil(span_x / width * target_w)) + 2)
    offset = (canvas_w - target_w) // 2

    sample_count = min(max(canvas_w * target_h * 8, 60_000), 400_000)
    points, _ = trimesh.sample.sample_surface(mesh, sample_count)
    px = np.clip(
        (points[:, 0] / width * (target_w - 1) + offset + target_w / 2).astype(int),
        0, canvas_w - 1,
    )
    py = np.clip(((1.0 - (points[:, 1] - low[1]) / span_y) * (target_h - 1)).astype(int), 0, target_h - 1)
    projected = np.zeros((target_h, canvas_w), dtype=bool)
    projected[py, px] = True
    projected = binary_closing(projected, structure=np.ones((3, 3)))

    ref = np.zeros((target_h, canvas_w), dtype=bool)
    ref[:, offset:offset + target_w] = np.asarray(
        Image.fromarray(mask).resize((target_w, target_h), Image.Resampling.NEAREST)
    ).astype(bool)
    inter = int((projected & ref).sum())
    union = int((projected | ref).sum())
    iou = inter / union if union else 0.0
    return float(iou), {
        "iou": round(float(iou), 4),
        "projectedPixels": int(projected.sum()),
        "referencePixels": int(ref.sum()),
        "resolution": [canvas_w, target_h],
        "samples": int(sample_count),
    }


def texture_score(mesh: trimesh.Trimesh) -> tuple[float, dict]:
    """贴图拉伸：按三维面积加权，统计拉伸落在理想区间内的表面占比。

    每个三角形算 UV 面积 / 三维面积，用面积加权中位数归一。
    面积加权是关键——掠射角上的碎三角形数量多但几乎不占视觉面积，
    按个数统计会让指标被这些碎片主导，严重低估实际观感。
    """
    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None)
    if uv is None or len(uv) != len(mesh.vertices):
        return 0.0, {"note": "无 UV 贴图，本项不计分"}
    uv = np.asarray(uv, dtype=float)
    tri = np.asarray(mesh.faces)
    a3 = np.asarray(mesh.area_faces, dtype=float)
    u, v = uv[tri, 0], uv[tri, 1]
    a2 = np.abs((u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0])) / 2
    valid = (a3 > 1e-12) & (a2 > 1e-12)
    if valid.sum() < 10:
        return 0.0, {"note": "有效贴图三角形不足"}
    areas, ratio = a3[valid], a2[valid] / a3[valid]
    order = np.argsort(ratio)
    cumulative = np.cumsum(areas[order])
    median = float(ratio[order][np.searchsorted(cumulative, cumulative[-1] / 2)])
    normalized = ratio / max(median, 1e-12)
    # 拉伸在 0.5~2 倍之间视为可接受（纹理密度相差一倍以内肉眼难辨）。
    good = (normalized >= 0.5) & (normalized <= 2.0)
    well_textured = float(areas[good].sum() / areas.sum())
    return well_textured, {
        "wellTexturedArea": round(well_textured, 3),
        "stretchP90": round(float(np.percentile(normalized, 90)), 3),
        "stretchP10": round(float(np.percentile(normalized, 10)), 3),
        "texturedFaces": int(valid.sum()),
    }


def evidence_score(uncertainty: np.ndarray | None) -> tuple[float, dict]:
    if uncertainty is None or not len(uncertainty):
        return 0.0, {"note": "无可观测性估计"}
    observed = float((uncertainty < 0.33).mean())
    inferred = float((uncertainty > 0.66).mean())
    # 标定基准：回转体的侧面上，法线与视线夹角小于 48°（u<0.33）的部分
    # 理论上约占 arccos(0.67)/π ≈ 26%，取 0.25 作单视图满分线。
    # 多视角重建能把更多表面纳入直接观测，分数会相应更高。
    score = float(np.clip(observed / 0.25, 0, 1))
    return score, {
        "observedRatio": round(observed, 3),
        "inferredRatio": round(inferred, 3),
        "singleViewBaseline": 0.25,
    }


def economy_score(mesh: trimesh.Trimesh) -> tuple[float, dict]:
    faces = len(mesh.faces)
    low, high = FACE_IDEAL
    if low <= faces <= high:
        score = 1.0
    elif faces < low:
        score = float(np.clip(faces / low, 0, 1))
    else:
        # 超出理想上限后线性衰减，到硬上限归零。
        score = float(np.clip(1.0 - (faces - high) / (FACE_HARD_MAX - high), 0, 1))
    return score, {"faces": faces, "idealRange": [low, high]}


def quality_report(
    mesh: trimesh.Trimesh,
    *,
    mask: np.ndarray | None = None,
    silhouette_width: float | None = None,
    uncertainty: np.ndarray | None = None,
    engine: str = "",
) -> dict:
    """合成 0–100 分。缺项按 0 计并在理由里写明，不静默跳过。"""
    items: dict[str, dict] = {}
    scores: dict[str, float] = {}

    scores["structure"], detail = structure_score(mesh)
    items["structure"] = detail
    if mask is not None and silhouette_width:
        scores["silhouette"], detail = silhouette_iou(mesh, mask, silhouette_width)
    else:
        scores["silhouette"], detail = 0.0, {"note": "缺少照片轮廓，无法评估保真度"}
    items["silhouette"] = detail
    scores["texture"], detail = texture_score(mesh)
    items["texture"] = detail
    scores["evidence"], detail = evidence_score(uncertainty)
    items["evidence"] = detail
    scores["economy"], detail = economy_score(mesh)
    items["economy"] = detail

    total = sum(scores[key] * WEIGHTS[key] for key in WEIGHTS) * 100
    grade = "优" if total >= 85 else "良" if total >= 70 else "中" if total >= 55 else "待改进"
    return {
        "version": 1,
        "engine": engine,
        "score": round(float(total), 1),
        "grade": grade,
        "items": {
            key: {
                "name": ITEM_LABELS[key][0],
                "note": ITEM_LABELS[key][1],
                "weight": WEIGHTS[key],
                "score": round(scores[key] * 100, 1),
                "detail": items[key],
            }
            for key in WEIGHTS
        },
        "method": "结构30 + 轮廓30 + 纹理15 + 证据15 + 经济10，缺项计0并标注",
    }