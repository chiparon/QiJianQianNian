"""历史轮廓和本服务生成 GLB 的测量与对比 API。"""
import io
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import trimesh
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

from . import config
from . import storage
from .morphology import compare_measurements, measure_mesh, measure_profile, normalize_mesh

router = APIRouter(prefix="/api", tags=["形态对比"])


def catalog():
    return {x['id']:x for x in storage.artifacts()}


class MeasureRequest(BaseModel):
    modelUrl: str | None = None
    artifactId: str | None = None


class CompareRequest(BaseModel):
    leftId: str
    rightId: str
    leftModelUrl: str | None = None
    rightModelUrl: str | None = None


def uploaded_model_ref(model_url):
    match = re.fullmatch(r"/files/([0-9a-fA-F-]{36})/(mesh|v[1-9][0-9]{0,2})\.glb", urlparse(model_url).path)
    if not match:
        raise HTTPException(422, "modelUrl 必须为重建服务生成的模型地址")
    return match.groups()


def local_model_path(model_url):
    task_id, variant = uploaded_model_ref(model_url)
    directory = Path(config.OUTPUT_DIR)
    target = directory / f"{task_id}.glb" if variant == 'mesh' else directory / f'{task_id}.agent' / f'{variant}.glb'
    if not target.is_file():
        raise HTTPException(404, "模型文件不存在")
    return target

def authorize_model(model_url,request):
    if not model_url:return
    # 保留历史轮廓的公开查询；上传网格的测量也校验账号归属。
    from .platform_routes import current_user
    user = current_user(request)
    if not user: raise HTTPException(401,'请先登录')
    task_id, variant = uploaded_model_ref(model_url)
    task = storage.reconstruction(task_id)
    if not task or task['owner_id']!=user['id']: raise HTTPException(404,'模型不存在')
    if variant != 'mesh' and not any(v['id'] == variant for v in task.get('versions', [])):
        raise HTTPException(404, '模型版本不存在')


def measure(artifact_id=None, model_url=None):
    try:
        if model_url:
            scene = trimesh.load(local_model_path(model_url), force="scene", process=False)
            # dump 合并应用每个节点的变换。
            mesh = scene.to_geometry()
            if len(mesh.faces) > 300_000:
                from .uncertainty import reduce_faces
                mesh = reduce_faces(mesh)
            return measure_mesh(mesh)
        item = catalog().get(artifact_id)
        if item is None:
            raise HTTPException(404, "参考器物不存在")
        result = measure_profile(item["shape"])
        result['method'] = item.get('modelMethod','历史示例轮廓')
        return result
    except (ValueError, TypeError, IndexError) as exc:
        raise HTTPException(422, f"形态测量失败：{exc}") from exc


def uploaded_measurement(data: bytes, up_axis: str):
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "GLB 文件不能超过 20MB")
    if len(data) < 20 or data[:4] != b"glTF" or int.from_bytes(data[8:12], "little") != len(data):
        raise HTTPException(422, "请上传有效且自包含的 GLB 文件")
    try:
        scene = trimesh.load(io.BytesIO(data), file_type="glb", force="scene", process=False)
        mesh = scene.to_geometry() if isinstance(scene, trimesh.Scene) else scene
        return measure_mesh(normalize_mesh(mesh, up_axis))
    except (ValueError, TypeError, IndexError, json.JSONDecodeError) as exc:
        raise HTTPException(422, f"GLB 形态测量失败：{exc}") from None


@router.post("/measure")
def api_measure(payload: MeasureRequest,request: Request):
    if bool(payload.modelUrl) == bool(payload.artifactId):
        raise HTTPException(422, "请提供 modelUrl 或 artifactId 中的一项")
    authorize_model(payload.modelUrl,request)
    return measure(payload.artifactId, payload.modelUrl)


@router.post("/compare")
def api_compare(payload: CompareRequest,request: Request):
    authorize_model(payload.leftModelUrl,request)
    authorize_model(payload.rightModelUrl,request)
    left = measure(payload.leftId, payload.leftModelUrl)
    right = measure(payload.rightId, payload.rightModelUrl)
    left_label = "我的瓷器" if payload.leftModelUrl else catalog()[payload.leftId]["name"]
    right_label = "我的瓷器" if payload.rightModelUrl else catalog()[payload.rightId]["name"]
    result = compare_measurements(left, right, left_label, right_label)
    left_item = catalog().get(payload.leftId,{})
    right_item = catalog().get(payload.rightId,{})
    result['featureRows'] = [{'label':label,'left':left_item.get(key,'上传对象尚无馆藏记录') if not payload.leftModelUrl else '上传对象尚无馆藏记录',
                            'right':right_item.get(key,'')} for label,key in [('所属时期','period'),('制作工艺','summary'),('文化与年代','history')]]
    result['sources'] = left_item.get('sources',[])+right_item.get('sources',[])
    return {"id": f"{payload.leftId}-vs-{payload.rightId}",
            "leftId": payload.leftId, "rightId": payload.rightId, **result}


@router.post("/compare/upload")
async def compare_uploaded_model(
    rightId: str = Form(...),
    upAxis: str = Form("y"),
    label: str = Form("导入模型"),
    file: UploadFile = File(...),
):
    """直接比较上传 GLB 与馆藏器物；文件仅在内存中处理，不写入服务器。"""
    data = await file.read(20 * 1024 * 1024 + 1)
    left = uploaded_measurement(data, upAxis)
    right = measure(rightId)
    right_item = catalog().get(rightId)
    if right_item is None:
        raise HTTPException(404, "参考器物不存在")
    left_label = (label.strip() or "导入模型")[:80]
    result = compare_measurements(left, right, left_label, right_item["name"])
    result["featureRows"] = [
        {"label": title, "left": "导入模型暂无馆藏记录", "right": right_item.get(key, "")}
        for title, key in [("所属时期", "period"), ("制作工艺", "summary"), ("文化与年代", "history")]
    ]
    result["sources"] = right_item.get("sources", [])
    return {"id": f"upload-vs-{rightId}", "leftId": "uploaded-glb", "rightId": rightId, **result}


_COMPARE_EXPLAIN_CACHE = {}
_COMPARE_PRESET = {'mtime': None, 'data': {}}


def preset_comparisons():
    """读取 data/compare_explanations.json 里预置的对比分析，按文件修改时间热更新。"""
    path = Path(__file__).resolve().parents[1] / 'data' / 'compare_explanations.json'
    if not path.exists():
        return {}
    mtime = path.stat().st_mtime
    if _COMPARE_PRESET['mtime'] != mtime:
        try:
            _COMPARE_PRESET['data'] = json.loads(path.read_text(encoding='utf-8'))
            _COMPARE_PRESET['mtime'] = mtime
        except ValueError:
            return {}
    return _COMPARE_PRESET['data']


@router.post('/compare/explain')
def explain_comparison(payload: CompareRequest,request: Request):
    # 常用对比组合已经预置好分析，命中时直接返回，不调用模型。
    preset = preset_comparisons().get(f'{payload.leftId}|{payload.rightId}')
    if preset:
        return {**preset, 'cached': True, 'source': 'preset'}
    # 同一组器物的差异分析只生成一次，第二次直接返回，避免重复等待与重复计费。
    # 导入 GLB 时左侧固定叫 uploaded-glb，不同文件会撞车，这种模式不缓存。
    cache_key = None if payload.leftId == 'uploaded-glb' else (
        payload.leftId, payload.rightId, payload.leftModelUrl or '', payload.rightModelUrl or '')
    cached = _COMPARE_EXPLAIN_CACHE.get(cache_key) if cache_key else None
    if cached:
        return {**cached, 'cached': True}
    comparison=api_compare(payload,request)
    from .knowledge import text_of
    from .providers import text_completion,ProviderError
    items=[storage.artifact_by_id(artifact_id) for artifact_id in [payload.leftId,payload.rightId]]
    items=[item for item in items if item]
    sources=[dict(item['sources'][0],id=i+1) for i,item in enumerate(items)]
    evidence='\n\n'.join(f'[{i+1}] {text_of(item)}' for i,item in enumerate(items))
    try:
        answer=text_completion([{'role':'system','content':'根据形态测量与馆藏资料，比较两件器物的比例、纹饰和制作工艺。用[1]等编号引用资料。'
            '不将馆藏记录当作上传器物的身份，不推测资料没有记载的变化原因。中文300字以内。'},
            {'role':'user','content':f'测量：{json.dumps(comparison["rows"],ensure_ascii=False)}\n左侧：{comparison.get("leftLabel")}；右侧：{comparison.get("rightLabel")}\n资料：{evidence}'}])
    except ProviderError as exc:raise HTTPException(502,str(exc)) from None
    result = {'answer':answer,'sources':sources}
    if cache_key:
        _COMPARE_EXPLAIN_CACHE[cache_key] = result
    return {**result, 'cached': False}
