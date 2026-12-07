"""形制指纹 API：以形搜形、特征查看与检索指标。

馆藏索引在进程内构建一次并缓存；权重按 Fisher 判别比学习，
留一验证时被查询的那一件不参与权重估计，指标可复现。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from . import storage
from .fingerprint import FEATURE_LABELS, FingerprintIndex, fingerprint, fisher_weights
from .morphology_routes import authorize_model, measure

router = APIRouter(prefix="/api/fingerprint", tags=["形制指纹"])

_LOCK = threading.Lock()
_INDEX: dict = {"signature": None, "index": None, "weight": None, "metrics": None}
_PRESET: dict = {"mtime": None, "data": {}}


def photo_variants():
    """读取离线算好的照片轮廓指纹（fingerprint_eval.py --save 生成）。

    照片轮廓要跑分割和网格化，20 件约十几秒，不适合放在请求里现算，
    因此离线生成、按文件修改时间热加载；文件缺失时退化为纯馆藏轮廓索引。
    """
    path = Path(__file__).resolve().parents[1] / "data" / "fingerprints.json"
    if not path.exists():
        return {}
    mtime = path.stat().st_mtime
    if _PRESET["mtime"] != mtime:
        try:
            _PRESET["data"] = json.loads(path.read_text(encoding="utf-8"))
            _PRESET["mtime"] = mtime
        except ValueError:
            return {}
    return _PRESET["data"]


def _build():
    items = storage.artifacts()
    preset = photo_variants()
    entries = []
    for item in items:
        try:
            fp = fingerprint({"shape": item["shape"]})
        except (ValueError, KeyError, TypeError):
            continue
        entry = {
            "id": item["id"],
            "name": item["name"],
            "category": item.get("category", ""),
            "dynasty": item.get("dynastyName", ""),
            "period": item.get("period", ""),
            "imageUrl": item.get("imageUrl"),
            "fingerprint": fp,
        }
        photo = (preset.get(item["id"]) or {}).get("variants", {}).get("photo")
        if photo:
            entry["variants"] = {"photo": photo}
        entries.append(entry)
    if not entries:
        raise HTTPException(503, "馆藏轮廓不足，无法建立形制索引")
    index = FingerprintIndex(entries)
    labels = np.asarray([e["category"] for e in entries])
    weight = fisher_weights(index.matrix, labels, index.keys)
    has_photo = any(e.get("variants") for e in entries)
    metrics = {
        "catalog": index.leave_one_out("category", query_source="catalog"),
        "photo": index.leave_one_out("category", query_source="photo") if has_photo else None,
        "dynasty": index.leave_one_out("dynasty"),
        "hasPhoto": has_photo,
    }
    return {"index": index, "weight": weight, "metrics": metrics}


def ensure_index():
    items = storage.artifacts()
    preset = photo_variants()
    signature = (len(items), tuple(x["id"] for x in items), len(preset))
    with _LOCK:
        if _INDEX["signature"] != signature:
            built = _build()
            _INDEX.update(built, signature=signature)
        return _INDEX["index"], _INDEX["weight"], _INDEX["metrics"]


class FingerprintRequest(BaseModel):
    artifactId: str | None = None
    modelUrl: str | None = None


class SearchRequest(FingerprintRequest):
    top: int = 5


def _target_fingerprint(payload: FingerprintRequest, request: Request):
    if bool(payload.modelUrl) == bool(payload.artifactId):
        raise HTTPException(422, "请提供 modelUrl 或 artifactId 中的一项")
    authorize_model(payload.modelUrl, request)
    if payload.modelUrl:
        # 重建时已经算好指纹，直接取用：口径与评估脚本一致，也省去再加载大网格。
        from .morphology_routes import uploaded_model_ref

        task_id, variant = uploaded_model_ref(payload.modelUrl)
        task = storage.reconstruction(task_id) or {}
        porcelain = task.get("porcelain", {}) if variant in ('mesh', task.get('currentVersion')) else {}
        if not porcelain and (record := next((item for item in task.get('versions', []) if item['id'] == variant), None)):
            from .agent_pipeline import version_geometry
            try:
                porcelain = version_geometry(task, record)
            except FileNotFoundError:
                raise HTTPException(404, '模型版本文件不存在') from None
        stored = porcelain.get("fingerprint")
        params = porcelain.get("params")
        if stored and params:
            return stored, params
    measurement = measure(payload.artifactId, payload.modelUrl)
    try:
        return fingerprint(measurement), measurement
    except ValueError as exc:
        raise HTTPException(422, f"形制指纹提取失败：{exc}") from exc


@router.get("/schema")
def schema():
    """特征定义，前端据此渲染，避免两处各写一份说明。"""
    index, _, _ = ensure_index()
    return {
        "version": 1,
        "keys": index.keys,
        "labels": {key: {"name": FEATURE_LABELS[key][0], "note": FEATURE_LABELS[key][1]}
                   for key in index.keys},
        "method": "高度归一 + 腹径归一 + 比例特征 + 傅里叶描述子",
        "distance": "Fisher 判别比加权欧氏距离，指数映射为相似度",
        "sampleCount": 128,
    }


@router.get("/metrics")
def metrics():
    """留一验证结果，可直接引用到报告与答辩。"""
    index, _, cached = ensure_index()
    def brief(result):
        return {k: result[k] for k in ("top1", "top3", "top5", "total")} if result else None
    photo = cached.get("photo")
    return {
        "total": len(index.entries),
        "weighting": "fisher-learned（查询件的全部表征均不参与权重与尺度估计）",
        "dualRepresentation": bool(cached.get("hasPhoto")),
        "category": brief(cached["catalog"]),
        "photoQuery": brief(photo),
        "dynasty": brief(cached["dynasty"]),
        "details": (photo or cached["catalog"])["details"],
    }


@router.post("")
def compute(payload: FingerprintRequest, request: Request):
    fp, measurement = _target_fingerprint(payload, request)
    return {"fingerprint": fp, "measurement": measurement}


@router.post("/search")
def search(payload: SearchRequest, request: Request):
    """以形搜形：返回馆藏中形制最接近的若干件。"""
    if not 1 <= payload.top <= 20:
        raise HTTPException(422, "返回数量请在 1 到 20 之间")
    fp, measurement = _target_fingerprint(payload, request)
    index, weight, _ = ensure_index()
    # 查询本身就是馆藏件时把它排除，否则永远命中自己。
    exclude = payload.artifactId if not payload.modelUrl else None
    hits = index.search(fp["vector"], top=payload.top, exclude=exclude, weight=weight)
    query_item = storage.artifact_by_id(payload.artifactId) if exclude else None
    results = []
    for hit in hits:
        results.append({
            "id": hit["id"],
            "name": hit["name"],
            "category": hit["category"],
            "dynasty": hit["dynasty"],
            "period": hit["period"],
            "imageUrl": hit["imageUrl"],
            "similarity": hit["similarity"],
            "matchedBy": hit.get("matchedBy", "catalog"),
            "sameCategory": bool(query_item and hit["category"] == query_item.get("category")),
        })
    return {
        "query": {
            "artifactId": payload.artifactId,
            "modelUrl": payload.modelUrl,
            "name": query_item["name"] if query_item else "我的器物",
            "category": query_item.get("category") if query_item else None,
        },
        "fingerprint": fp,
        "measurement": measurement,
        "results": results,
        "librarySize": len(index.entries),
    }
