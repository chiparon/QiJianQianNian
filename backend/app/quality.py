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
    points, _ = trimesh.sample.sample_surface(mesh, sample_count, seed=42)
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


def section_width_profile(vertices, axis):
    """Return the robust span along an axis as a function of relative height."""
    from scipy.ndimage import gaussian_filter1d

    y = vertices[:, 1]
    if not len(y) or np.ptp(y) < 1e-8:
        return None
    levels = np.linspace(.025, .975, 49)
    relative = (y - y.min()) / np.ptp(y)
    widths = np.full(len(levels), np.nan)
    for index, level in enumerate(levels):
        strip = vertices[np.abs(relative - level) <= .018, axis]
        if len(strip) >= 8:
            widths[index] = np.ptp(np.quantile(strip, [.015, .985]))
    valid = np.isfinite(widths)
    if valid.sum() < 12:
        return None
    widths = gaussian_filter1d(np.interp(levels, levels[valid], widths[valid]), .8)
    return levels, widths


def neck_start(vertices):
    """Find the first sustained narrowing above the widest part of the belly."""
    profile = section_width_profile(vertices, 0)
    if profile is None:
        return .75
    levels, widths = profile
    body = np.flatnonzero((levels >= .23) & (levels < .68))
    widest = body[np.argmax(widths[body])]
    for index in np.flatnonzero((levels >= max(.60, levels[widest] + .12)) & (levels <= .82)):
        if np.all(widths[index:index + 3] <= .55 * widths[widest]):
            return float(levels[index])
    return .75


def _neck_section_ratios(mesh, start):
    """Measure the central section; detached ear sections are not the neck."""
    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    heights = np.linspace(start + .055, .92, 6)
    neck, rim = [], []
    for level in [*heights, .955, .975]:
        plane = center.copy()
        plane[1] = bounds[0, 1] + level * mesh.extents[1]
        try:
            path = mesh.section(plane_origin=plane, plane_normal=[0, 1, 0])
            loops = path.discrete if path is not None else []
        except (IndexError, ValueError):
            continue
        contours = [np.asarray(contour)[:, [0, 2]] for contour in loops]
        # At a ring with inner and outer loops, keep the larger central contour.
        central = [loop for loop in contours if abs((loop[:, 0].min() + loop[:, 0].max()) / 2 - center[0])
                   < max(.04 * mesh.extents[0], .6 * np.ptp(loop[:, 0]))]
        if not central:
            continue
        width, depth = max((np.ptp(loop, axis=0) for loop in central), key=lambda span: span[0])
        if width > 1e-6 and depth > 1e-6:
            (neck if level <= .92 else rim).append((width, depth))
    # Prefer the narrow central rings when a cross-section includes attached ears.
    neck.sort(key=lambda span: span[0])
    central_neck = neck[:max(1, (len(neck) + 1) // 2)]
    return tuple(float(np.median([depth / width for width, depth in rings])) if rings else None
                 for rings in (central_neck, rim))


def porcelain_checks(mesh, diagnosis):
    """Estimate vessel section ratios and emit only bounded, actionable corrections."""
    from scipy.spatial import cKDTree

    points, _ = trimesh.sample.sample_surface(mesh, 18000, seed=42)
    points[:, 1] -= mesh.bounds[0, 1]
    points[:, 1] /= mesh.extents[1]
    base = points[points[:, 1] < .075]
    foot = points[(points[:, 1] >= .075) & (points[:, 1] < .17)]
    belly = points[(points[:, 1] > .23) & (points[:, 1] < .70)]
    # Use the same sections for width and depth. The narrower shoulder can
    # retain more depth after a belly edit and must not set the belly's depth.
    sections = []
    belly_bands = np.linspace(.23, .70, 17)
    for bottom, top in zip(belly_bands[:-1], belly_bands[1:]):
        section = belly[(belly[:, 1] >= bottom) & (belly[:, 1] < top)]
        if len(section) >= 20:
            sections.append(np.ptp(np.quantile(section[:, [0, 2]], [.01, .99], axis=0), axis=0))
    sections.sort(key=lambda span: span[0], reverse=True)
    main_belly = sections[:max(1, len(sections) // 3)]
    ratio = float(np.median([depth / max(width, .01) for width, depth in main_belly])) if main_belly else None
    expansion = None
    if len(base) >= 30 and len(foot) >= 30:
        base_width = np.ptp(np.quantile(base[:, [0, 2]], [.02, .98], axis=0), axis=0)
        foot_width = np.ptp(np.quantile(foot[:, [0, 2]], [.02, .98], axis=0), axis=0)
        expansion = float(np.max(base_width / np.maximum(foot_width, .01)))
    target = (diagnosis['depthRatio'] or .33) if diagnosis['flatProfile'] else None
    neck_y = neck_start(mesh.vertices) if target else None
    neck_ratio, rim_ratio = _neck_section_ratios(mesh, neck_y) if neck_y is not None else (None, None)
    symmetry = None
    if diagnosis['axisSymmetric'] is True:
        centered = points.copy()
        centered[:, 1] *= mesh.extents[1]
        mirrored = centered * [-1, 1, 1]
        symmetry = float(np.quantile(cKDTree(centered).query(mirrored)[0], .9) / max(mesh.extents[0], .01))
    defects, actions = [], {}
    critical = False
    if expansion is not None and expansion > 1.25 and diagnosis['hasReflection'] is True:
        defects.append(f'底部截面外扩约 {(expansion - 1):.0%}，疑似倒影粘连')
        actions['floor'] = .07
        critical = expansion > 1.5
    if target and ratio is not None and ratio > target * 1.22:
        defects.append(f'腹部厚宽比约 {ratio:.0%}，高于器型先验 {target:.0%}')
        actions['depth'] = float(np.clip(target / ratio, .38, .86))
        critical = critical or ratio > max(.65, target * 1.65)
    elif target and ratio is not None and ratio < target * .78:
        defects.append(f'腹部厚宽比约 {ratio:.0%}，低于器型先验 {target:.0%}')
        actions['depth'] = float(np.clip(target / max(ratio, .01), 1.12, 1.35))
    if neck_ratio is not None and not .82 <= neck_ratio <= 1 / .82:
        defects.append(f'颈部中心截面厚宽比约 {neck_ratio:.0%}，圆度不足')
    if rim_ratio is not None and not .82 <= rim_ratio <= 1 / .82:
        defects.append(f'器口截面厚宽比约 {rim_ratio:.0%}，圆度不足')
    if symmetry is not None and symmetry > .035:
        defects.append('主体左右镜像偏差较大')
        actions['symmetry'] = .45
    measurements = {'baseExpansion': expansion, 'depthRatio': ratio,
                    'expectedDepthRatio': target, 'symmetryError': symmetry,
                    'neckStart': neck_y, 'neckDepthRatio': neck_ratio, 'rimDepthRatio': rim_ratio}
    return measurements, defects, actions, critical


def remove_dangling_triangles(mesh):
    """Repair tiny mesh-decimation flaps only when their removal restores a closed surface."""
    if mesh.is_watertight:
        return mesh
    counts = np.bincount(mesh.edges_unique_inverse)
    incidence = counts[mesh.edges_unique_inverse].reshape(-1, 3)
    flaps = (np.count_nonzero(incidence == 1, axis=1) == 2) & (np.count_nonzero(incidence == 3, axis=1) == 1)
    small = mesh.area_faces <= mesh.area * .00008
    if not flaps.any() or flaps.sum() > 8 or np.any(flaps & ~small):
        return mesh
    candidate = mesh.copy()
    candidate.update_faces(~flaps)
    candidate.remove_unreferenced_vertices()
    return candidate if candidate.is_watertight and candidate.is_winding_consistent else mesh


def round_vessel_sections(mesh):
    """Sample the outer envelope at equal heights and angles, ignoring any nested cavity."""
    height = float(mesh.extents[1])
    if height <= 0:
        return None
    levels = np.linspace(.075, .988, 43)
    edges = mesh.vertices[mesh.edges_unique]
    low, high = (edges[:, :, 1].min(axis=1), edges[:, :, 1].max(axis=1))
    section_centers, section_radii = [], []
    count = 64
    for level in levels:
        y = mesh.bounds[0, 1] + height * level
        intersecting = (low <= y) & (high > y)
        a, b = edges[intersecting].transpose(1, 0, 2)
        if len(a) < 12:
            return None
        points = (a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None])[:, [0, 2]]
        extreme = np.quantile(points, [.02, .98], axis=0)
        center = extreme.mean(axis=0)
        offsets = points - center
        direction = np.mod(np.arctan2(offsets[:, 1], offsets[:, 0]) * count / (2 * np.pi), count)
        sectors = np.floor(direction + .5).astype(int) % count
        radii = np.zeros(count)
        np.maximum.at(radii, sectors, np.linalg.norm(offsets, axis=1))
        supported = np.flatnonzero(radii > 0)
        if len(supported) < count * .32:
            return None
        radii = np.interp(np.arange(count), supported, radii[supported], period=count)
        section_centers.append(center)
        section_radii.append(radii)
    return levels, np.asarray(section_centers), np.asarray(section_radii)


def round_vessel_metrics(sections):
    levels, centers, radius = sections
    shoulder = (levels > .70) & (levels < .935)
    rim = levels > .945
    belly = (levels > .29) & (levels < .57)
    center_belly = np.median(centers[belly], axis=0)
    median = np.median(radius, axis=1)
    difference = np.abs(radius / median[:, None] - 1)
    side_span = (radius[:, 16] + radius[:, 48]) / (radius[:, 0] + radius[:, 32])
    return {
        'shoulderRoundError': float(np.quantile(difference[shoulder], .90)),
        'rimRoundError': float(np.quantile(difference[rim], .90)),
        'shoulderOffset': float(np.quantile(np.linalg.norm(centers[shoulder] - center_belly, axis=1) / median[shoulder], .9)),
        'roundBodyRatio': float(np.median(side_span[belly])),
    }


def eligible_round_vessel(mesh, surface, diagnosis):
    """Require photo and mesh evidence before a round prior may modify a vessel."""
    import re
    from scipy.ndimage import binary_fill_holes, label, median_filter
    from .mouth_cavity import covered_mouth

    diagnosis = diagnosis or {}
    side_ratio = (diagnosis.get('sideEvidence') or {}).get('ratio')
    if (surface is None or not getattr(surface, 'glaze', {}).get('lowTexture') or not mesh.is_watertight
            or diagnosis.get('flatProfile') is True
            or any(isinstance(ratio, (int, float)) and ratio < .78 for ratio in (side_ratio, diagnosis.get('depthRatio')))
            or diagnosis.get('attachments') or covered_mouth(diagnosis)
            or re.search(r'双耳|单耳|衔枝耳|抱月|扁壶|扁瓶|带把|带柄|执壶|带流|执柄|净瓶|提梁', diagnosis.get('type') or '')):
        return None
    mask = surface.mask
    holes, _ = label(binary_fill_holes(mask) & ~mask)
    if np.bincount(holes.ravel())[1:].max(initial=0) > mask.sum() * .0007:
        return None
    h, w = mask.shape
    left = mask.argmax(axis=1)
    right = w - 1 - mask[:, ::-1].argmax(axis=1)
    valid = mask.any(axis=1)
    left = np.interp(np.arange(h), np.flatnonzero(valid), left[valid])
    right = np.interp(np.arange(h), np.flatnonzero(valid), right[valid])
    center = (left + right) / 2
    width = right - left
    body = slice(int(h * .12), int(h * .80))
    protrusion = width - median_filter(width, size=max(5, int(h * .13) | 1), mode='nearest')
    if (np.quantile(np.abs(center[body] - np.median(center[body])), .90) > w * .085
            or np.quantile(protrusion[body], .94) > w * .067):
        return None
    sections = round_vessel_sections(mesh)
    if sections is None:
        return None
    metrics = round_vessel_metrics(sections)
    if not .78 <= metrics['roundBodyRatio'] <= 1.30:
        return None
    if not (metrics['shoulderRoundError'] > .092 or metrics['shoulderOffset'] > .07 or metrics['rimRoundError'] > .12):
        return None
    return sections, metrics


def mouth_quality(mesh, parts, diagnosis):
    import re
    from .mouth_cavity import cavity_faces, covered_mouth, inspect_mouth
    from .photo_surface import sample_mesh_colors

    profile = inspect_mouth(mesh, diagnosis)
    measurements = {'mouthState': 'covered' if covered_mouth(diagnosis) else 'unknown',
                    'cavityDepthRatio': None, 'cavitySaturationRatio': None, 'cavityChromaSpread': None}
    if profile is None:
        return measurements, [], {}
    measurements['mouthState'] = profile.state
    if profile.state == 'covered':
        return measurements, [], {}
    measurements['cavityDepthRatio'] = round(profile.depth_ratio, 4) if profile.state == 'open' else 0.
    if profile.state == 'sealed':
        expected_open = 'open' in (diagnosis.get('mouthMode'), diagnosis.get('mouthObservation')) or re.search(r'瓶|壶|杯|碗', diagnosis.get('type') or '')
        if expected_open:
            return measurements, ['应开口器物的顶部检出封口，建议检查俯视图'], {'mouth': .75} if mesh.is_watertight else {}
        return measurements, ['顶部疑似封口，请先确认器物是否有盖'], {}

    chroma, weights = [], []
    for part in parts:
        faces = np.flatnonzero(cavity_faces(part, profile))
        if len(faces):
            rgb = sample_mesh_colors(part, part.triangles_center[faces], faces)
            chroma.extend(np.ptp(rgb, axis=1))
            weights.extend(part.area_faces[faces])
    if not weights or not np.any(weights):
        return measurements, [], {}
    chroma, weights = np.asarray(chroma), np.asarray(weights)
    saturation = float(np.average(chroma > 60, weights=weights))
    spread = float(np.quantile(chroma, .90) - np.quantile(chroma, .10))
    measurements.update(cavitySaturationRatio=round(saturation, 4), cavityChromaSpread=round(spread, 2))
    if saturation > .07 and spread > 30:
        return measurements, [f'俯视内腔约 {saturation:.0%} 区域出现彩色纹理异常，建议清理放射状拉丝'], {'cavity': 1.}
    return measurements, [], {}
