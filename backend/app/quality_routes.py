"""重建质量评分 API：单件体检、评分口径与横向对照指标。

重建成功时分数已随任务落库，查询直接取用；离线评测结果
（quality_eval.py --save）按文件修改时间热加载，供对照表与答辩引用。
"""
from __future__ import annotations

import json
import statistics
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from . import storage
from .morphology_routes import authorize_model, uploaded_model_ref
from .quality import FACE_HARD_MAX, FACE_IDEAL, ITEM_LABELS, WEIGHTS

router = APIRouter(prefix="/api/quality", tags=["重建质量"])

_LOCK = threading.Lock()
_PRESET: dict = {"mtime": None, "data": None}
_ITEM_KEYS = ("structure", "silhouette", "texture", "evidence", "economy")


def offline_scores():
    """读取离线横向评测结果；文件缺失时返回 None，接口退化为只提供单件查询。"""
    path = Path(__file__).resolve().parents[1] / "data" / "quality_scores.json"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    with _LOCK:
        if _PRESET["mtime"] != mtime:
            try:
                _PRESET["data"] = json.loads(path.read_text(encoding="utf-8"))
                _PRESET["mtime"] = mtime
            except ValueError:
                return None
        return _PRESET["data"]


class QualityRequest(BaseModel):
    taskId: str | None = None
    modelUrl: str | None = None


@router.get("/schema")
def schema():
    """评分口径。前端据此渲染，避免说明文字在两处各写一份。"""
    return {
        "version": 1,
        "keys": list(_ITEM_KEYS),
        "labels": {k: {"name": ITEM_LABELS[k][0], "note": ITEM_LABELS[k][1], "weight": WEIGHTS[k]}
                   for k in _ITEM_KEYS},
        "grades": [{"min": 85, "label": "优"}, {"min": 70, "label": "良"},
                   {"min": 55, "label": "中"}, {"min": 0, "label": "待改进"}],
        "faceIdeal": list(FACE_IDEAL),
        "faceHardMax": FACE_HARD_MAX,
        "method": "五项分量各自归一到 0–1 后加权合成 0–100，每项附原始数值",
        "caveat": "测量轨网格由照片掩膜生成，其轮廓保真属构造性优势；"
                  "跨引擎比较时该项主要反映生成轨偏离照片轮廓的程度。",
    }


@router.get("/metrics")
def metrics():
    """各引擎在同一批馆藏照片上的横向对照，可直接引用到报告。"""
    data = offline_scores()
    if not data:
        return {"available": False, "note": "尚未生成离线评测结果，运行 backend/quality_eval.py --save"}
    rows = data.get("rows", [])
    engines = []
    for name in data.get("engines", []):
        group = [r for r in rows if r.get("engine") == name]
        if not group:
            continue
        items = {}
        for key in _ITEM_KEYS:
            values = [r["items"][key]["score"] for r in group]
            items[key] = {"mean": round(statistics.mean(values), 1), "min": round(min(values), 1)}
        ious = [r["items"]["silhouette"]["detail"].get("iou", 0) for r in group]
        engines.append({
            "engine": name,
            "total": len(group),
            "scoreMean": round(statistics.mean(r["score"] for r in group), 1),
            "scoreMedian": round(statistics.median(r["score"] for r in group), 1),
            "items": items,
            "iouMean": round(statistics.mean(ious), 4),
            "iouMin": round(min(ious), 4),
            "facesMedian": int(statistics.median(r.get("faces", 0) for r in group)),
            "elapsedMedianMs": int(statistics.median(r.get("elapsedMs", 0) for r in group)),
        })
    return {
        "available": True,
        "generatedAt": data.get("generatedAt"),
        "weights": WEIGHTS,
        "caveat": data.get("caveat"),
        "engines": engines,
        "rows": [{k: r[k] for k in ("id", "name", "engine", "score", "grade", "faces", "elapsedMs")}
                 for r in rows],
    }


@router.post("")
def compute(payload: QualityRequest, request: Request):
    """单件质量报告。重建时算好的直接取用，没有则现算一次。"""
    if bool(payload.modelUrl) == bool(payload.taskId):
        raise HTTPException(422, "请提供 modelUrl 或 taskId 中的一项")
    authorize_model(payload.modelUrl, request)
    task_id, variant = (payload.taskId, None) if payload.taskId else uploaded_model_ref(payload.modelUrl)
    task = storage.reconstruction(task_id)
    if not task:
        raise HTTPException(404, "找不到这次重建记录")
    # 直接传 taskId 时同样要校验归属，不能绕过 modelUrl 那条鉴权。
    if not payload.modelUrl:
        from .platform_routes import current_user

        user = current_user(request)
        if not user or task.get("owner_id") != user["id"]:
            raise HTTPException(404, "找不到这次重建记录")
    if task.get("status") != "success":
        raise HTTPException(422, "这次重建尚未成功完成，无法评分")
    stored = task.get("quality") or task.get("porcelain", {}).get("quality")
    if variant and variant != 'mesh':
        stored = next((v['quality'] for v in task.get('versions', []) if v['id'] == variant), None)
    if stored:
        return {**stored, "source": "cached", "taskId": task_id}
    raise HTTPException(422, "这次重建早于质量评分上线，请重新重建后再查看")
