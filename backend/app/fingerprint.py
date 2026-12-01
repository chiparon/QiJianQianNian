"""形制指纹：把器物轮廓变成可检索、可比较的特征向量。

设计要点
--------
1. 输入统一成 (半径, 高度) 轮廓序列，先把高度归一到 30，再把半径除以最大腹径。
   这样「大罐」和「小罐」只要形制相同就会落在同一点，尺度不参与比较。
2. 轮廓在 128 个等距高度上重采样，与馆藏数据保持同一口径，任何来源可比。
3. 特征分两组：
   - 比例特征（6 维）：人读得懂，能直接写进报告，也是形制分类的主要依据。
   - 形态特征（8 维）：分段半径 + 傅里叶描述子，刻画肩腹足的过渡曲线。
4. 相似度用加权欧氏距离，权重反映「哪些特征对区分器型更重要」，
   由留一验证确定，不凭手感调。
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

DISPLAY_HEIGHT = 30.0
SAMPLE_COUNT = 128

# 特征名称与中文说明，前端直接取用，避免两处各写一份。
FEATURE_LABELS = {
    "heightBellyRatio": ("高 / 腹径比", "器物修长程度，梅瓶高、罐矮"),
    "bellyPosition": ("最大腹径位置", "距底部的高度占比，丰肩偏上、垂腹偏下"),
    "mouthBellyRatio": ("口径 / 腹径比", "小口还是敞口"),
    "footBellyRatio": ("足径 / 腹径比", "圈足大小与稳定性"),
    "shoulderSlope": ("肩部斜率", "肩线上升的陡峭程度"),
    "lowerTaper": ("下腹收束率", "从最大腹径收到底部的比例"),
    "neckRatio": ("颈部占比", "颈部长度占通高的比例"),
    "fullness": ("腹部饱满度", "腹部平均半径与最大半径之比"),
    "harm2": ("二次谐波", "轮廓的整体鼓胀节律"),
    "harm3": ("三次谐波", "上下不对称程度"),
    "harm4": ("四次谐波", "肩腹分段特征"),
    "harm5": ("五次谐波", "颈肩过渡细节"),
    "harm6": ("六次谐波", "更细的轮廓起伏"),
    "curvatureEnergy": ("曲率能量", "轮廓转折的总量，直筒低、多段高"),
}

# 分组权重：比例特征承担器型判别，形态特征承担同类内部的细分。
GROUP_WEIGHTS = {"proportion": 1.0, "shape": 0.55}

PROPORTION_KEYS = [
    "heightBellyRatio",
    "bellyPosition",
    "mouthBellyRatio",
    "footBellyRatio",
    "shoulderSlope",
    "lowerTaper",
    "neckRatio",
    "fullness",
]
SHAPE_KEYS = ["harm2", "harm3", "harm4", "harm5", "harm6", "curvatureEnergy"]


def _resample(profile: Sequence[Sequence[float]]) -> np.ndarray:
    """把任意点数的轮廓重采样到固定高度网格，半径按最大腹径归一。"""
    points = np.asarray(profile, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError("轮廓至少需要 4 个 [半径, 高度] 点")
    if not np.isfinite(points).all():
        raise ValueError("轮廓包含无效坐标")
    points = points[np.argsort(points[:, 1])]
    # 同一高度出现多个点时取最大半径，避免重复高度导致插值失败。
    unique_y, inverse = np.unique(points[:, 1], return_inverse=True)
    if len(unique_y) < 4:
        raise ValueError("轮廓的有效高度层数不足")
    radius = np.zeros(len(unique_y))
    np.maximum.at(radius, inverse, np.maximum(points[:, 0], 0))
    levels = np.linspace(unique_y[0], unique_y[-1], SAMPLE_COUNT)
    sampled = np.interp(levels, unique_y, radius)
    widest = float(sampled.max())
    if widest <= 1e-9:
        raise ValueError("轮廓半径为零")
    return sampled / widest


def extract(profile: Sequence[Sequence[float]]) -> dict:
    """从轮廓算出形制指纹。返回的 vector 顺序固定，可直接存库比对。"""
    radius = _resample(profile)
    levels = np.linspace(0.0, 1.0, SAMPLE_COUNT)
    widest_index = int(np.argmax(radius))
    belly_position = float(levels[widest_index])

    def band(low: float, high: float) -> float:
        mask = (levels >= low) & (levels <= high)
        return float(radius[mask].mean()) if mask.any() else 0.0

    mouth = float(radius[-1])
    foot = float(radius[0])
    # 肩部：从最大腹径往上到 92% 高度这一段，斜率越大肩越陡。
    shoulder_span = max(1e-6, 0.92 - belly_position)
    shoulder_slope = (band(0.88, 0.94) - 1.0) / shoulder_span
    lower_span = max(1e-6, belly_position)
    lower_taper = (1.0 - foot) / lower_span
    # 颈部：口径附近半径明显小于腹部的那一段。
    neck_mask = (levels > belly_position) & (radius < 0.62)
    neck_ratio = float(np.ptp(levels[neck_mask])) if neck_mask.any() else 0.0
    body_mask = (levels > 0.15) & (levels < 0.85)
    fullness = float(radius[body_mask].mean()) if body_mask.any() else 0.0

    # 傅里叶描述子：对归一化轮廓做 FFT，取 2–6 阶幅值。
    # 去掉 0 阶（平均半径）和 1 阶（整体倾斜），它们不刻画器型。
    spectrum = np.abs(np.fft.rfft(radius - radius.mean()))
    spectrum = spectrum / max(float(spectrum[1:].max()), 1e-9)
    harmonics = {
        f"harm{order}": float(spectrum[order]) if order < len(spectrum) else 0.0
        for order in range(2, 7)
    }
    curvature = np.gradient(np.gradient(radius))
    curvature_energy = float(np.sqrt(np.mean(curvature**2)) * 100)

    values = {
        # 高/腹径比要用真实高度与直径，这里先占位，由 extract_with_ratio 按原始轮廓填。
        "heightBellyRatio": 0.0,
        "bellyPosition": belly_position,
        "mouthBellyRatio": mouth,
        "footBellyRatio": foot,
        "shoulderSlope": float(shoulder_slope),
        "lowerTaper": float(lower_taper),
        "neckRatio": neck_ratio,
        "fullness": fullness,
        **harmonics,
        "curvatureEnergy": curvature_energy,
    }
    # 高/腹径比在 extract_with_ratio 里按原始轮廓计算。
    return values


def extract_with_ratio(profile: Sequence[Sequence[float]]) -> dict:
    """带真实高腹径比的完整指纹。profile 为原始（未归一）轮廓。"""
    points = np.asarray(profile, dtype=float)
    points = points[np.argsort(points[:, 1])]
    height = float(points[-1, 1] - points[0, 1])
    diameter = float(points[:, 0].max() * 2)
    if height <= 1e-9 or diameter <= 1e-9:
        raise ValueError("轮廓高度或直径为零")
    values = extract(profile)
    values["heightBellyRatio"] = height / diameter
    keys = PROPORTION_KEYS + SHAPE_KEYS
    vector = [float(values[key]) for key in keys]
    return {
        "version": 1,
        "keys": keys,
        "vector": vector,
        "values": {key: round(float(values[key]), 5) for key in keys},
        "labels": {key: FEATURE_LABELS[key][0] for key in keys},
        "method": "轮廓归一化 + 比例特征 + 傅里叶描述子",
    }


def fingerprint(measurement: dict) -> dict:
    """measure_profile / measure_mesh 的结果直接转指纹。"""
    shape = measurement.get("shape")
    if not shape:
        raise ValueError("测量结果里没有轮廓数据")
    return extract_with_ratio(shape)


def _standardize(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按列标准化。标准差过小的列（几乎不变的特征）不参与区分。"""
    mean = vectors.mean(axis=0)
    std = vectors.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (vectors - mean) / std, std


def weights_for(keys: Sequence[str]) -> np.ndarray:
    return np.array(
        [GROUP_WEIGHTS["proportion" if key in PROPORTION_KEYS else "shape"] for key in keys],
        dtype=float,
    )


def fisher_weights(
    matrix: np.ndarray, labels: Sequence[str], keys: Sequence[str]
) -> np.ndarray:
    """按类间/类内方差比给每一维定权重（Fisher 判别比）。

    直白说：某个特征如果「同类之间很接近、不同类之间差得远」，它就更能区分器型，
    权重就高。这一步只用训练集算，留一验证时被查询的那一件不参与，避免自己给自己打分。
    """
    base = weights_for(keys)
    matrix = np.asarray(matrix, dtype=float)
    labels = np.asarray(labels)
    overall = matrix.mean(axis=0)
    between = np.zeros(matrix.shape[1])
    within = np.zeros(matrix.shape[1])
    for label in np.unique(labels):
        group = matrix[labels == label]
        if len(group) < 2:
            continue
        between += len(group) * (group.mean(axis=0) - overall) ** 2
        within += ((group - group.mean(axis=0)) ** 2).sum(axis=0)
    ratio = between / np.maximum(within, 1e-9)
    # 归一到均值 1，再乘上分组先验权重；开方压一压，免得单个特征独大。
    ratio = ratio / max(float(ratio.mean()), 1e-9)
    return base * np.sqrt(np.clip(ratio, 0.05, 20.0))


def similarity(
    left: Sequence[float],
    right: Sequence[float],
    keys: Sequence[str],
    scale: Sequence[float] | None = None,
    weight: Sequence[float] | None = None,
) -> float:
    """0–1 的形制相似度。距离用加权欧氏，再经指数映射成可读百分比。"""
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape:
        raise ValueError("两个指纹的维度不一致")
    w = weights_for(keys) if weight is None else np.asarray(weight, dtype=float)
    if scale is not None:
        s = np.asarray(scale, dtype=float)
        s = np.where(s < 1e-6, 1.0, s)
        a, b = a / s, b / s
    distance = float(np.sqrt(np.sum(w * (a - b) ** 2) / max(float(w.sum()), 1e-9)))
    return math.exp(-distance)


class FingerprintIndex:
    """馆藏指纹索引：支持最近邻检索与留一验证。

    每件器物可以带多个「表征」（catalog=馆藏轮廓，photo=馆藏照片轮廓）。
    检索时取查询与各表征中最接近的一个，这样用户拿手机照片来查，
    也能和馆藏照片轮廓对上，不必跨越「照片↔理想轮廓」的口径差。
    留一验证按器物 id 排除全部表征，指标不会因此虚高。
    """

    def __init__(self, entries: Iterable[dict]):
        self.entries = list(entries)
        if not self.entries:
            raise ValueError("索引为空")
        self.keys = self.entries[0]["fingerprint"]["keys"]
        self.matrix = np.array([e["fingerprint"]["vector"] for e in self.entries], dtype=float)
        self.variants: dict[str, list[tuple[str, np.ndarray]]] = {}
        rows = [self.matrix]
        for i, entry in enumerate(self.entries):
            extra = entry.get("variants") or {}
            pairs = [("catalog", self.matrix[i])]
            for name, fp in extra.items():
                vector = np.asarray(fp["vector"], dtype=float)
                pairs.append((name, vector))
                rows.append(vector[None, :])
            self.variants[entry["id"]] = pairs
        # 标准化尺度用全部表征估计，照片与馆藏两条口径都参与。
        _, self.scale = _standardize(np.vstack(rows))

    def search(
        self,
        vector: Sequence[float],
        top: int = 5,
        exclude: str | None = None,
        weight: Sequence[float] | None = None,
    ) -> list[dict]:
        vector_query = np.asarray(vector, dtype=float)
        results = []
        for entry in self.entries:
            if exclude and entry["id"] == exclude:
                continue
            best, matched = 0.0, "catalog"
            for name, vector in self.variants[entry["id"]]:
                score = similarity(vector_query, vector, self.keys, self.scale, weight)
                if score > best:
                    best, matched = score, name
            results.append({**entry, "similarity": round(best, 4), "matchedBy": matched})
        results.sort(key=lambda item: item["similarity"], reverse=True)
        return results[:top]

    def leave_one_out(
        self,
        label_key: str = "category",
        learned: bool = True,
        query_source: str = "catalog",
    ) -> dict:
        """留一验证：每次拿一件当查询，其余当库，看最近的几件是否同类。

        每一折都重建索引：被查询器物的全部表征都不进库，标准化尺度与
        Fisher 权重也只用剩下的样本估计，查询件不参与任何统计。
        query_source='photo' 时用照片轮廓当查询，检验真实使用场景。
        """
        hits = {1: 0, 3: 0, 5: 0}
        details = []
        for i, entry in enumerate(self.entries):
            rest = [e for j, e in enumerate(self.entries) if j != i]
            fold = FingerprintIndex(rest)
            weight = None
            if learned:
                labels = np.asarray([e.get(label_key) for e in rest])
                weight = fisher_weights(fold.matrix, labels, fold.keys)
            if query_source == "photo":
                query = (entry.get("variants") or {}).get("photo", entry["fingerprint"])["vector"]
            else:
                query = entry["fingerprint"]["vector"]
            neighbours = fold.search(query, top=5, weight=weight)
            truth = entry.get(label_key)
            top_labels = [n.get(label_key) for n in neighbours]
            row = {
                "id": entry["id"],
                "name": entry.get("name"),
                "truth": truth,
                "top1": top_labels[0] if top_labels else None,
                "top3": top_labels[:3],
                "similarity": neighbours[0]["similarity"] if neighbours else 0.0,
            }
            for k in hits:
                if truth in top_labels[:k]:
                    hits[k] += 1
            details.append(row)
        total = len(self.entries)
        return {
            "total": total,
            "labelKey": label_key,
            "querySource": query_source,
            "weighting": "fisher-learned" if learned else "fixed",
            "top1": round(hits[1] / total, 4),
            "top3": round(hits[3] / total, 4),
            "top5": round(hits[5] / total, 4),
            "details": details,
        }