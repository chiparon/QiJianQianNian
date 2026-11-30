# -*- coding: utf-8 -*-
"""同一张图、多个单图引擎横向对比。

POST /api/engine-compare          上传一张图并指定引擎，返回 compareId
GET  /api/engine-compare/{id}     查询整体与各引擎状态、指标
GET  /api/engine-compare/{id}/mesh/{engine}.glb   下载某个引擎的归一化产物

注意：/api/compare 已被 morphology_routes 用于两件器物形态对比，本模块用独立前缀避免冲突。

所有引擎产物统一朝向与展示高度，可并排查看几何和同源照片纹理。
"""
import io
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

import trimesh
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from . import config, storage
from .photo_surface import apply_photo_texture, export_photo_model, photo_surface
from .platform_routes import require_user
from .reconstruction_engine import _available, reconstruct
from .uncertainty import drop_degenerate_components, normalize_mesh, orient_engine_mesh

router = APIRouter(prefix="/api/engine-compare", tags=["engine-compare"])

# 对比任务串行执行，避免多个引擎同时占满显存。
_gate = threading.Semaphore(1)

# 允许参与对比的单图引擎（sf3d 按团队当前决定暂不开放）。
SUPPORTED = ("triposr", "instantmesh", "hunyuan")
DEFAULT_ENGINES = ("triposr", "hunyuan")


# --------------------------------------------------------------------------
# 持久化（同一 SQLite 文件，独立表）
# --------------------------------------------------------------------------
def _connect():
    db = sqlite3.connect(storage.DB_PATH, timeout=20)
    db.row_factory = sqlite3.Row
    db.execute(
        """CREATE TABLE IF NOT EXISTS compare_jobs(
            id TEXT PRIMARY KEY, owner_id TEXT, data TEXT NOT NULL, created REAL NOT NULL)"""
    )
    return db


def _save(job_id, data, owner):
    with _connect() as db:
        db.execute(
            "INSERT INTO compare_jobs VALUES(?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET data=excluded.data",
            (job_id, owner, json.dumps(data, ensure_ascii=False), time.time()),
        )


def _load(job_id):
    with _connect() as db:
        row = db.execute("SELECT * FROM compare_jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        return None
    return {"owner_id": row["owner_id"], **json.loads(row["data"])}


# --------------------------------------------------------------------------
# 指标计算
# --------------------------------------------------------------------------
def _run_compare(job_id, image_bytes, engines, owner):
    started = time.time()
    job_dir = Path(config.OUTPUT_DIR) / "compare" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        atlas = None
        texture_warning = None
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                _, atlas, _ = photo_surface(image)
        except (OSError, RuntimeError, ValueError) as exc:
            texture_warning = f"照片纹理提取失败：{exc}"[:300]

        with _gate:
            for name in engines:
                job = _load(job_id)
                if job["status"] == "cancelled":
                    return
                job["results"][name]["status"] = "running"
                job["results"][name]["stage"] = "引擎推理中"
                _save(job_id, job, owner)

                t0 = time.time()
                try:
                    mesh, _ = reconstruct(
                        image_bytes, lambda stage, value: None, engine=name,
                    )
                    mesh = normalize_mesh(orient_engine_mesh(drop_degenerate_components(mesh), name))
                    glb_path = job_dir / f"{name}.glb"
                    mesh.export(str(glb_path))

                    result = {
                        "status": "success",
                        "engine": name,
                        "vertices": len(mesh.vertices),
                        "faces": len(mesh.faces),
                        "elapsedMs": int((time.time() - t0) * 1000),
                        "geometricWatertight": mesh.is_watertight,
                        "euler": int(mesh.euler_number),
                        "glbSizeBytes": glb_path.stat().st_size,
                        "meshUrl": f"/api/engine-compare/{job_id}/mesh/{name}.glb",
                    }
                    if atlas is not None:
                        try:
                            textured = apply_photo_texture(mesh, atlas)
                            export_photo_model(textured, job_dir / f"{name}.textured.glb")
                            result["texturedMeshUrl"] = result["meshUrl"] + "?textured=true"
                        except (OSError, RuntimeError, ValueError) as exc:
                            result["textureWarning"] = f"照片纹理导出失败：{exc}"[:300]
                    elif texture_warning:
                        result["textureWarning"] = texture_warning
                except Exception as exc:  # noqa: BLE001 单个引擎失败不拖垮其他
                    result = {
                        "status": "error",
                        "engine": name,
                        "error": str(exc)[:500],
                        "elapsedMs": int((time.time() - t0) * 1000),
                    }

                job = _load(job_id)
                job["results"][name] = result
                _save(job_id, job, owner)

        job = _load(job_id)
        statuses = [r["status"] for r in job["results"].values()]
        job["status"] = "success" if all(s == "success" for s in statuses) else (
            "partial" if any(s == "success" for s in statuses) else "error"
        )
        job["totalElapsedMs"] = int((time.time() - started) * 1000)
        _save(job_id, job, owner)
    except Exception as exc:  # noqa: BLE001
        job = _load(job_id)
        if job and job["status"] != "cancelled":
            job["status"] = "error"
            job["error"] = str(exc)[:500]
            _save(job_id, job, owner)


# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------
@router.post("")
async def create_compare(
    file: UploadFile = File(...),
    engines: str = Form(default=""),
    user=Depends(require_user),
):
    image_bytes = await file.read(12 * 1024 * 1024 + 1)
    if len(image_bytes) > 12 * 1024 * 1024:
        raise HTTPException(413, "图片不能超过 12MB")
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image.thumbnail((1600, 1600))
    except Exception:  # noqa: BLE001
        raise HTTPException(422, "无法读取图片") from None

    if engines.strip():
        requested = [x.strip().lower() for x in engines.split(",") if x.strip()]
        unknown = [x for x in requested if x not in SUPPORTED]
        if unknown:
            raise HTTPException(422, f"不支持的引擎：{', '.join(unknown)}")
    else:
        requested = list(DEFAULT_ENGINES)
    # 去重保留顺序；点名了不可用的引擎就直接说明，避免悄悄少跑一个。
    chosen = list(dict.fromkeys(requested))
    not_ready = [name for name in chosen if not _available(name)]
    if not_ready:
        raise HTTPException(409, "这些引擎当前不可用：" + "、".join(not_ready))

    job_id = str(uuid.uuid4())
    results = {
        name: {"engine": name, "status": "pending", "stage": "等待处理"}
        for name in chosen
    }
    job = {
        "compareId": job_id,
        "status": "processing",
        "engines": chosen,
        "results": results,
        "created": time.time(),
    }
    _save(job_id, job, user["id"])
    threading.Thread(
        target=_run_compare,
        args=(job_id, image_bytes, chosen, user["id"]),
        daemon=True,
    ).start()
    return _load(job_id)


@router.get("/{job_id}")
def get_compare(job_id: str, user=Depends(require_user)):
    job = _load(job_id)
    if not job or job["owner_id"] != user["id"]:
        raise HTTPException(404, "对比任务不存在")
    return job


@router.get("/{job_id}/mesh/{engine}.glb")
def compare_mesh(job_id: str, engine: str, textured: bool = False, user=Depends(require_user)):
    job = _load(job_id)
    if not job or job["owner_id"] != user["id"]:
        raise HTTPException(404, "对比任务不存在")
    if engine not in job["engines"]:
        raise HTTPException(404, "该引擎未参与对比")
    name = f"{engine}.textured.glb" if textured else f"{engine}.glb"
    path = Path(config.OUTPUT_DIR) / "compare" / job_id / name
    if not path.is_file():
        raise HTTPException(404, "模型尚未生成")
    return FileResponse(path, media_type="model/gltf-binary")
