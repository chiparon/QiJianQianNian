"""器见千年 API 与持久化重建任务。"""
import io
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from typing import Literal

from . import config, storage
from .comparison_routes import router as comparison_router
from .fingerprint_routes import router as fingerprint_router
from .morphology_routes import router as morphology_router
from .multiview_routes import router as multiview_router
from .platform_routes import current_user, inspect_image, require_user, router as platform_router
from .providers import ProviderError, provider_status
from .quality import quality_report
from .quality_routes import router as quality_router
from .uncertainty import (
    build_report, compute_coarse_shape, drop_degenerate_components, make_heatmap_mesh,
    normalize_mesh, orient_engine_mesh, reduce_faces, straighten_vessel, vertex_uncertainty,
)

app = FastAPI(title='器见千年 · 文物学习平台')
app.include_router(comparison_router)
app.include_router(fingerprint_router)
app.include_router(morphology_router)
app.include_router(multiview_router)
app.include_router(quality_router)
app.include_router(platform_router)
(storage.DATA_DIR / 'images').mkdir(exist_ok=True)
app.mount('/media', StaticFiles(directory=storage.DATA_DIR / 'images'), name='media')
app.add_middleware(CORSMiddleware, allow_origins=[
                       'http://localhost:5173','http://127.0.0.1:5173',
                       'http://localhost','https://localhost','capacitor://localhost'],
                   allow_credentials=True, allow_methods=['*'], allow_headers=['*'])
_worker = threading.Semaphore(1)
_file_signing_key = secrets.token_bytes(32)
MODEL_LOADED = False


def _file_ticket(task_id, filename, expires):
    message = f'{task_id}/{filename}/{expires}'.encode()
    return hmac.new(_file_signing_key,message,hashlib.sha256).hexdigest()


def _valid_file_ticket(task_id, filename, ticket):
    try:
        expires_text,signature = ticket.split('.',1)
        expires = int(expires_text)
    except (AttributeError,ValueError):
        return False
    return expires >= int(time.time()) and hmac.compare_digest(
        signature,_file_ticket(task_id,filename,expires))


def _recognize_for_reconstruction(image_bytes):
    """Use cloud recognition when available without making it a rebuild prerequisite."""
    try:
        return inspect_image(image_bytes), None
    except ProviderError as exc:
        return {
            'category': '未知',
            'type': '上传器物',
            'features': [],
            'decorationFeatures': [],
            'note': '未进行云端器型识别；三维模型由本地重建引擎生成。',
            'model': 'local-fallback',
        }, str(exc)[:200]


def owned_task(task_id, user):
    task = storage.reconstruction(task_id)
    if not task or task['owner_id'] != user['id']: raise HTTPException(404,'任务不存在')
    return task


def update(task_id, **values):
    def mutate(task):
        if task['status'] == 'cancelled':
            return False
        task.update(values)
    if storage.mutate_reconstruction(task_id, mutate) is None:
        raise RuntimeError('任务已取消')


def _warm_explanations(porcelain_id, name, category, context):
    """重建完成后在后台把五个部位的讲解一次生成好，避免进讲解页后逐个部位等待。"""
    try:
        from .platform_routes import explain_parts_for_upload
        explain_parts_for_upload(porcelain_id, name, category, context)
    except Exception:
        pass


# 没量过通高时按器型给的常见尺寸（单位 cm，取馆藏 20 件的同类型中位数以后可继续补）。
_TYPICAL_HEIGHT_CM = (
    ('梅瓶', 32), ('罐', 28), ('瓶', 26), ('尊', 30), ('壶', 22),
    ('碗', 8), ('盏', 5), ('盘', 4), ('洗', 6), ('炉', 12), ('枕', 12), ('盒', 8),
)
_DEFAULT_HEIGHT_CM = 26


def _estimate_height_cm(recognition):
    """按识别出的器型给一个常见通高，只用于换算，精度不如自己量。"""
    text = '；'.join(str(recognition.get(key) or '') for key in ('category', 'type', 'note'))
    for key, value in _TYPICAL_HEIGHT_CM:
        if key in text:
            return float(value)
    return float(_DEFAULT_HEIGHT_CM)


def _fingerprint_of(params):
    """重建时顺手算好形制指纹，检索直接用，不必再加载几十兆网格。"""
    from .fingerprint import fingerprint
    try:
        return fingerprint(params)
    except (ValueError, KeyError, TypeError):
        return None


def _finish_silhouette_task(task_id, image_bytes, recognition, height_cm, started):
    """测量轨：照片轮廓直接成网格，纯 CPU，不加载任何生成模型。

    与生成轨的区别在证据来源：网格每一层的半径都取自照片轮廓像素，
    比例不会被模型「美化」，因此可以拿去做尺寸测量和跨器物对比。
    """
    from .front_surface import FrontSurface
    from .photo_surface import export_photo_model
    from .morphology import measure_profile
    with Image.open(io.BytesIO(image_bytes)) as image:
        surface = FrontSurface(image)
    update(task_id, stage='按照片轮廓生成网格', progress=60)
    mesh = normalize_mesh(surface.build_mesh())
    # marching cubes 的原始输出动辄三四十万面，对轮廓体是浪费：
    # 二次误差简化到 12 万面后轮廓 IoU 不降反升，水密性保持，文件和显存都省一大截。
    if len(mesh.faces) > 120_000:
        update(task_id, stage='简化冗余网格', progress=68)
        mesh = reduce_faces(mesh)
    update(task_id, stage='生成可观测性热力图', progress=82)
    uncertainty = vertex_uncertainty(mesh)
    heatmap = make_heatmap_mesh(mesh, uncertainty)
    report = build_report(mesh, uncertainty, (time.time() - started) * 1000)
    update(task_id, stage='写入完整三维模型', progress=90)
    textured = surface.texture(mesh.copy())
    export_photo_model(textured, Path(config.OUTPUT_DIR) / f'{task_id}.glb')
    heatmap.export(str(Path(config.OUTPUT_DIR) / f'{task_id}.heatmap.glb'))
    update(task_id, stage='评估重建质量', progress=92)
    quality = quality_report(textured, mask=surface.mask, silhouette_width=surface.width,
                             uncertainty=uncertainty, engine='silhouette')
    update(task_id, stage='简化浏览网格', progress=93)
    low = mesh.simplify_quadric_decimation(face_count=18000) if len(mesh.faces) > 18000 else mesh.copy()
    update(task_id, stage='写入浏览模型', progress=96)
    export_photo_model(surface.texture(low), Path(config.OUTPUT_DIR) / f'{task_id}.preview.glb')
    update(task_id, stage='计算形态参数', progress=98)
    shape = compute_coarse_shape(mesh)
    params = measure_profile(shape)
    measured = None
    height_source = 'input'
    if not height_cm:
        height_cm = _estimate_height_cm(recognition)
        height_source = 'estimated'
    scale = float(height_cm) / 30.0
    measured = {
        'heightCm': round(float(height_cm), 1),
        'mouthCm': round(params['mouthDiameter'] * scale, 1),
        'bellyCm': round(params['maxBellyDiameter'] * scale, 1),
        'footCm': round(params['footDiameter'] * scale, 1),
        'bellyPosition': round(params['bellyPosition'], 3),
        'heightSource': height_source,
        'unit': '厘米（按输入的通高换算）' if height_source == 'input'
                else '厘米（按器型常见尺寸推测换算）',
        'method': '照片轮廓 + 通高标定' if height_source == 'input'
                  else '照片轮廓 + 器型常见尺寸推测',
    }
    parts = [{'id':key,'name':name,'yMin':a*30,'yMax':b*30,'formDescription':'','history':'','knowledge':''}
             for key,name,a,b in [('foot','器足',0,.12),('mouth','器口',.92,1),('neck','器颈',.75,.92),('decoration','纹饰区域',.45,.60),('body','器身',.12,.75)]]
    projection = {**surface.projection, 'geometry': 'front-silhouette',
                  'method': '照片轮廓测量重建，正面纹饰直接投影'}
    model_url = f'/files/{task_id}/mesh.glb?v=measure-1'
    preview_url = f'/files/{task_id}/preview.glb?v=measure-1'
    porcelain = dict(id=task_id,name=recognition['type'],dynasty='unknown',dynastyName='年代未定',period='',
        category=recognition['category'],summary=recognition['note'],description=recognition['note'],history='',
        formFeatures=recognition['features'],decorationFeatures=recognition['decorationFeatures'],craftFeatures=[],
        shape=shape,params=params,parts=parts,sources=[],modelMethod='照片轮廓测量重建（纯 CPU）· 正面纹饰投影',
        textureProjection=projection,imageUrl=f'/files/{task_id}/image.jpg',modelUrl=model_url,measured=measured,
        fingerprint=_fingerprint_of(params),quality=quality,
        glaze={'color':'#ede5d3','roughness':.38,'metalness':.05,'clearcoat':.5,'decoration':'plain','bumpScale':.06})
    update(task_id,status='success',stage='完成',progress=100,porcelain=porcelain,shape=shape,resolvedEngine='silhouette',
           report={**report,'elapsedMs':int((time.time()-started)*1000)},textureProjection=projection,
           modelUrl=model_url,previewUrl=preview_url,
           heatmapUrl=f'/files/{task_id}/heatmap.glb',note=porcelain['modelMethod'],measured=measured,
           quality=quality)
    if (os.environ.get('QJQN_WARM_EXPLAIN', 'true').lower() not in {'0', 'false', 'no', 'off'}
            and recognition.get('model') != 'local-fallback'):
        context = '；'.join(x for x in [
            recognition.get('type'), recognition.get('category'),
            *recognition.get('features', []), *recognition.get('decorationFeatures', []),
            recognition.get('note') or '',
        ] if x)
        threading.Thread(target=_warm_explanations,
                         args=(task_id, porcelain['name'], recognition.get('category'), context),
                         daemon=True).start()


def _run_task(task_id, image_bytes, engine=None, requested_mouth='auto', height_cm=None):
    global MODEL_LOADED
    started = time.time()
    try:
        with _worker:
            update(task_id,stage='器物识别',progress=8)
            recognition, recognition_warning = _recognize_for_reconstruction(image_bytes)
            recognition_update = dict(recognition=recognition,stage='加载三维模型',progress=20)
            if recognition_warning:
                recognition_update['recognitionWarning'] = recognition_warning
            update(task_id,**recognition_update)
            if engine == 'silhouette':
                _finish_silhouette_task(task_id, image_bytes, recognition, height_cm, started)
                return
            from .photo_surface import photo_surface, apply_photo_texture, export_photo_model
            from .reconstruction_engine import reconstruct
            mesh, engine = reconstruct(image_bytes,lambda stage,value: update(task_id,stage=stage,progress=value),engine=engine)
            MODEL_LOADED = True
            if engine in {'triposr', 'hunyuan'}:
                mesh = drop_degenerate_components(mesh)
                if mesh.is_watertight and mesh.volume < 0:
                    mesh.invert()
            mesh = normalize_mesh(straighten_vessel(orient_engine_mesh(mesh, engine)))
            update(task_id,stage='校正正面轮廓与纹饰',progress=79)
            surface = aligned = None
            if engine in {'triposr', 'hunyuan'}:
                from .front_surface import FrontSurface
                from .upload_body import round_upload_body
                from .upload_surface import (
                    QUICK_SURFACE_VERSION, UPLOAD_SURFACE_VERSION, find_opening, fit_opening, smooth_quick_mesh,
                    upload_exterior_atlas, upload_texture,
                )
                from .upload_topology import preview_preserves_openings, quick_handle_band, refine_upload_topology
                if engine == 'triposr':
                    mesh = normalize_mesh(smooth_quick_mesh(mesh))
                try:
                    with Image.open(io.BytesIO(image_bytes)) as image:
                        surface = FrontSurface(image)
                    aligned = surface.align_mesh(mesh)
                except ValueError:
                    pass
            if surface is not None:
                if aligned is not None:
                    mesh = aligned
                quick = engine == 'triposr'
                handle_band = quick_handle_band(surface) if quick else None
                if quick:
                    mesh = normalize_mesh(smooth_quick_mesh(mesh, passes=4))
                    mesh = round_upload_body(mesh, surface)
                    model_method = 'TripoSR 快速重建 · 器身校正与周向纹饰'
                else:
                    model_method = 'Hunyuan3D 精细重建 · 照片轮廓校正'
                mesh, mouth, mouth_status, mouth_source, handle_openings = refine_upload_topology(
                    mesh, surface, requested_mouth, handle_band=handle_band,
                )
                if mouth is not None and engine == 'hunyuan':
                    mesh = fit_opening(mesh, surface, mouth)
                    mouth = find_opening(mesh) or mouth
                projection = {
                    **surface.projection, 'version': QUICK_SURFACE_VERSION if quick else UPLOAD_SURFACE_VERSION,
                    'geometry': 'photo-aligned',
                    'method': '照片轮廓校正、正面纹饰投影与侧面纹样延续',
                    'mouth': mouth_status, 'mouthSource': mouth_source,
                    'handleOpenings': handle_openings,
                }
                if mouth is not None:
                    projection['method'] += '与器口独立贴图'
                exterior = upload_exterior_atlas(surface, quick=quick, handle_band=handle_band)
                texture_mesh = lambda target: upload_texture(target, surface, mouth, exterior, handle_band=handle_band)
            else:
                with Image.open(io.BytesIO(image_bytes)) as image:
                    _, atlas, projection = photo_surface(image)
                texture_mesh = lambda target: apply_photo_texture(target, atlas)
                model_method = f'{engine.upper()} 单图重建 + 前后镜像纹饰'
            # 生成轨原始输出常到五六十万面，手机转不动、GLB 也大；
            # 在拓扑保护下压到 12 万面，轮廓几乎不变，加载和显存都明显轻。
            if len(mesh.faces) > 120_000:
                update(task_id,stage='简化冗余网格',progress=80)
                mesh = reduce_faces(mesh)
            update(task_id,stage='生成可观测性热力图',progress=82)
            uncertainty = vertex_uncertainty(mesh)
            heatmap = make_heatmap_mesh(mesh,uncertainty)
            report=build_report(mesh,uncertainty,(time.time()-started)*1000)
            update(task_id,stage='写入完整三维模型',progress=90)
            full_mesh = texture_mesh(mesh.copy())
            export_photo_model(full_mesh,Path(config.OUTPUT_DIR)/f'{task_id}.glb')
            heatmap.export(str(Path(config.OUTPUT_DIR)/f'{task_id}.heatmap.glb'))
            update(task_id,stage='评估重建质量',progress=92)
            # 评分参照统一取照片前景掩膜；上传路径已有 surface，其余现算一次。
            quality_surface = surface
            if quality_surface is None:
                from .front_surface import FrontSurface as _QualitySurface
                with Image.open(io.BytesIO(image_bytes)) as image:
                    quality_surface = _QualitySurface(image)
            quality = quality_report(full_mesh, mask=quality_surface.mask,
                                     silhouette_width=quality_surface.width,
                                     uncertainty=uncertainty, engine=engine)
            update(task_id,stage='简化浏览网格',progress=93)
            low = mesh.simplify_quadric_decimation(face_count=18000) if len(mesh.faces) > 18000 else mesh.copy()
            if surface is not None and len(low.faces) < len(mesh.faces):
                if (mesh.is_watertight and (not low.is_watertight or low.euler_number != mesh.euler_number)
                        or not preview_preserves_openings(low, surface, handle_openings, mouth is not None)):
                    low = mesh.copy()
            update(task_id,stage='写入浏览模型',progress=96)
            export_photo_model(texture_mesh(low),Path(config.OUTPUT_DIR)/f'{task_id}.preview.glb')
            update(task_id,stage='计算形态参数',progress=98)
            shape = compute_coarse_shape(mesh)
            from .morphology import measure_profile
            params = measure_profile(shape)
            parts = [{'id':key,'name':name,'yMin':a*30,'yMax':b*30,'formDescription':'','history':'','knowledge':''}
                     for key,name,a,b in [('foot','器足',0,.12),('mouth','器口',.92,1),('neck','器颈',.75,.92),('decoration','纹饰区域',.45,.60),('body','器身',.12,.75)]]
            model_url = f'/files/{task_id}/mesh.glb?v=photo-{projection["version"]}'
            preview_url = f'/files/{task_id}/preview.glb?v=photo-{projection["version"]}'
            porcelain = dict(id=task_id,name=recognition['type'],dynasty='unknown',dynastyName='年代未定',period='',
                category=recognition['category'],summary=recognition['note'],description=recognition['note'],history='',
                formFeatures=recognition['features'],decorationFeatures=recognition['decorationFeatures'],craftFeatures=[],
                shape=shape,params=params,parts=parts,sources=[],modelMethod=model_method,textureProjection=projection,
                imageUrl=f'/files/{task_id}/image.jpg',modelUrl=model_url,fingerprint=_fingerprint_of(params),
                quality=quality,
                glaze={'color':'#ede5d3','roughness':.38,'metalness':.05,'clearcoat':.5,'decoration':'plain'})
            if engine in {'triposr', 'hunyuan'}:
                porcelain['glaze']['bumpScale'] = .075 if engine == 'triposr' else .10
            update(task_id,status='success',stage='完成',progress=100,porcelain=porcelain,shape=shape,resolvedEngine=engine,
                   report={**report,'elapsedMs':int((time.time()-started)*1000)},textureProjection=projection,
                   modelUrl=model_url,previewUrl=preview_url,
                   heatmapUrl=f'/files/{task_id}/heatmap.glb',note=model_method,quality=quality)
            # 识别成功时顺带把五个部位的讲解生成好：讲解页打开即可直接切换部位，不用逐个等。
            if (os.environ.get('QJQN_WARM_EXPLAIN', 'true').lower() not in {'0', 'false', 'no', 'off'}
                    and recognition.get('model') != 'local-fallback'):
                context = '；'.join(x for x in [
                    recognition.get('type'), recognition.get('category'),
                    *recognition.get('features', []), *recognition.get('decorationFeatures', []),
                    recognition.get('note') or '',
                ] if x)
                threading.Thread(target=_warm_explanations,
                                 args=(task_id, porcelain['name'], recognition.get('category'), context),
                                 daemon=True).start()
    except Exception as exc:
        task = storage.reconstruction(task_id)
        if task and task['status'] != 'cancelled': update(task_id,status='error',error=str(exc)[:600],stage='失败')


@app.on_event('startup')
def startup():
    storage.initialize()
    with storage.connect() as db:
        for row in db.execute('SELECT * FROM reconstructions').fetchall():
            task = json.loads(row['data'])
            if task['status']=='processing':
                task.update(status='error',stage='中断',error='服务重启中断了任务，请重新上传。')
                db.execute('UPDATE reconstructions SET data=? WHERE id=?',(json.dumps(task,ensure_ascii=False),row['id']))
            elif task.get('refinement', {}).get('status') == 'processing':
                task['refinement'] = dict(status='error', stage='精修中断', error='服务重启中断了本次精修。')
                db.execute('UPDATE reconstructions SET data=? WHERE id=?',(json.dumps(task,ensure_ascii=False),row['id']))
    if os.environ.get('QJQN_PRELOAD_MODELS','true').lower() not in {'0','false','no','off'}:
        from .reconstruction_engine import start_preload
        start_preload()


@app.get('/health')
def health():
    from .image_purifier import image_edit_configured
    from .reconstruction_engine import status
    engine_status = status()
    model_ready = engine_status.get('triposrModel',{}).get('status') == 'ready'
    try:
        from .triposr_engine import selected_device
        device = selected_device()
    except (ImportError, OSError):
        device = 'cpu'
    return {'ok':True,'modelLoaded':MODEL_LOADED or model_ready,'device':device,
            'agentImageEditing': image_edit_configured(),
            'visionOptionalForReconstruction':True,**engine_status,**provider_status()}


async def _read_reconstruction_image(file, height):
    image_bytes = await file.read(12*1024*1024+1)
    if len(image_bytes)>12*1024*1024: raise HTTPException(413,'图片不能超过12MB')
    height_cm = None
    if height not in (None, ''):
        try:
            height_cm = float(height)
        except (TypeError, ValueError):
            raise HTTPException(422,'器物通高请填写数字（厘米）') from None
        if not 1 <= height_cm <= 500:
            raise HTTPException(422,'器物通高请在 1 到 500 厘米之间')
    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.width*image.height>25_000_000: raise HTTPException(413,'图片像素过大')
        image = ImageOps.exif_transpose(image).convert('RGB'); image.thumbnail((1600,1600))
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError): raise HTTPException(422,'无法读取图片') from None
    output = io.BytesIO()
    image.save(output, format='JPEG', quality=94, subsampling=0)
    return output.getvalue(), height_cm


def _start_reconstruction(image, user, values, worker, args):
    task_id = str(uuid.uuid4())
    task = dict(taskId=task_id, status='processing', stage='等待处理', progress=0, created=time.time(), **values)
    if not storage.reserve_reconstruction(task_id, task, user['id']):
        raise HTTPException(409, '已有重建或精修任务进行中')
    try:
        if image is not None:
            Path(config.OUTPUT_DIR, f'{task_id}.jpg').write_bytes(image)
        threading.Thread(target=worker, args=(task_id, image, *args), daemon=True).start()
    except (OSError, RuntimeError):
        storage.delete_reconstruction(task_id)
        Path(config.OUTPUT_DIR, f'{task_id}.jpg').unlink(missing_ok=True)
        raise HTTPException(500, '无法启动重建任务') from None
    return {'taskId':task_id,'status':'processing','engine':values['engine'], **({'mode': values['mode']} if 'mode' in values else {})}


def _start_agentic(image, user, engine, height, multiview, rounds, baseline=False, shape_prior='auto', reflection_cut=None,
                   side_image=None, depth_hint=None, depth_override=None, capture_risks=(), mouth='auto', extra_views=None):
    from .agent_pipeline import run_pipeline
    from .reconstruction_engine import AGENT_ENGINES, agent_engine

    requested = engine.strip().lower() or 'auto'
    if requested not in {'auto', *AGENT_ENGINES}:
        raise HTTPException(422, '不支持的智能体重建引擎')
    if requested == 'dgx' and (baseline or side_image is None):
        raise HTTPException(422, 'DGX 需要正面和右侧面照片')
    if extra_views and requested != 'dgx':
        raise HTTPException(422, '额外视角仅用于 DGX 多视角引擎')
    try:
        resolved = agent_engine(requested)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from None
    return _start_reconstruction(image, user, dict(
        mode='cloud-direct' if baseline else 'agentic', engine=requested, resolvedEngine=resolved,
        enableMultiview=multiview, maxRefineRounds=rounds, inputHeightCm=height, shapePrior=shape_prior,
        reflectionCutOverride=reflection_cut,
        depthWidthRatioHint=depth_hint, depthWidthRatioOverride=depth_override, captureRisks=capture_risks,
        mouthMode=mouth,
        agentTrace=[], versions=[],
        originalImageUrl=None, purifiedImageUrl=None, multiviewUrls={},
    ), run_pipeline, (baseline, side_image, extra_views) if extra_views else (baseline, side_image))


@app.post('/api/reconstruct/agentic', status_code=202)
async def reconstruct_agentic(
    file: UploadFile=File(...), engine: str=Form('auto'),
    enableMultiview: bool=Form(True), maxRefineRounds: int=Form(2, ge=0, le=2),
    shapePrior: Literal['auto', 'flat']=Form('auto'),
    mouth: Literal['auto', 'open', 'covered']=Form('auto'),
    reflectionCut: float | None=Form(None, ge=.62, le=.97),
    side_image: UploadFile | None=File(None),
    left_image: UploadFile | None=File(None), back_image: UploadFile | None=File(None),
    depth_width_ratio_hint: float | None=Form(None, ge=.22, le=1.15),
    depth_width_ratio_override: float | None=Form(None, ge=.22, le=1.15),
    capture_risks: str=Form('', max_length=150),
    height: str=Form(None), user=Depends(require_user),
):
    image, height_cm = await _read_reconstruction_image(file, height)
    side = (await _read_reconstruction_image(side_image, None))[0] if side_image is not None else None
    if side is None and (depth_width_ratio_hint is not None or depth_width_ratio_override is not None):
        raise HTTPException(422, '厚宽比需配对实际侧面照片')
    extra = {k: (await _read_reconstruction_image(f, None))[0] for k, f in
             (('left', left_image), ('back', back_image)) if f is not None}
    images = [photo for photo in (image, side, *extra.values()) if photo is not None]
    if engine.strip().lower() == 'dgx' and len(set(images)) != len(images):
        raise HTTPException(422, '不同角度不能使用同一张图片')
    return _start_agentic(image, user, engine, height_cm, enableMultiview, maxRefineRounds,
                          shape_prior=shapePrior, reflection_cut=reflectionCut, side_image=side,
                          depth_hint=depth_width_ratio_hint, depth_override=depth_width_ratio_override,
                          capture_risks=capture_risks.split(','), mouth=mouth, extra_views=extra)


@app.post('/api/reconstruct/import', status_code=202)
async def import_reconstruction(model: UploadFile=File(...), photo: UploadFile | None=File(None),
                                shapePrior: Literal['auto', 'flat']=Form('auto'), user=Depends(require_user)):
    from .agent_pipeline import run_import
    from .external_model import MAX_UPLOAD_BYTES

    filename = (model.filename or '').replace('\\', '/').rsplit('/', 1)[-1]
    if not filename.lower().endswith('.glb'):
        raise HTTPException(422, '请选择 .glb 文件')
    if model.size is not None and model.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, 'GLB 文件不能超过 160 MiB')
    image = (await _read_reconstruction_image(photo, None))[0] if photo is not None else None
    path = None
    submitted = False
    try:
        with tempfile.NamedTemporaryFile(dir=config.OUTPUT_DIR, suffix='.upload', delete=False) as target:
            path = Path(target.name)
            length = 0
            while chunk := await model.read(2 * 1024**2):
                if not length and not chunk.startswith(b'glTF'):
                    raise HTTPException(422, '文件内容不是 GLB')
                length += len(chunk)
                if length > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, 'GLB 文件不能超过 160 MiB')
                target.write(chunk)
        if length < 20:
            raise HTTPException(422, 'GLB 文件不完整')
        result = _start_reconstruction(image, user, dict(
            mode='agentic', engine='external-glb', resolvedEngine='external-glb', shapePrior=shapePrior,
            agentTrace=[], versions=[], originalImageUrl=None, purifiedImageUrl=None, multiviewUrls={},
        ), run_import, (path, filename[:-4].strip()[:90] or '导入器物'))
        submitted = True
        return result
    finally:
        if path is not None and not submitted:
            path.unlink(missing_ok=True)


@app.post('/api/reconstruct')
async def reconstruct(file: UploadFile=File(...),engine: str=Form(None),mouth: str=Form('auto'),height: str=Form(None),user=Depends(require_user)):
    from .reconstruction_engine import CLOUD_ENGINES, SINGLE_IMAGE_ENGINES
    image, height_cm = await _read_reconstruction_image(file, height)
    requested = (engine or '').strip().lower() or None
    if requested == 'front':
        requested = 'auto'
    if requested in CLOUD_ENGINES:
        return _start_agentic(image, user, requested, height_cm, False, 0, baseline=True, mouth=mouth)
    if requested and requested not in {'auto',*SINGLE_IMAGE_ENGINES}:
        raise HTTPException(400,'不支持的引擎：'+requested+'，可选 auto、'+'、'.join(SINGLE_IMAGE_ENGINES))
    if mouth not in {'auto', 'open', 'covered'}:
        raise HTTPException(422,'器口状态请选择自动判断、敞口或有盖／封闭')
    return _start_reconstruction(image, user, {'engine': requested or 'auto'}, _run_task, (requested, mouth, height_cm))


@app.get('/api/task/{task_id}')
def task_status(task_id: str,user=Depends(require_user)):
    task = owned_task(task_id,user)
    result = {key:task.get(key) for key in ('taskId','status','stage','progress','error')}
    for key in ('mode', 'resolvedEngine', 'agentTrace', 'diagnosis', 'originalImageUrl', 'purifiedImageUrl',
                'multiviewUrls', 'versions', 'currentVersion', 'refinement', 'importStats'):
        if key in task:
            result[key] = task[key]
    return result


@app.delete('/api/task/{task_id}')
def cancel_task(task_id: str,user=Depends(require_user)):
    owned_task(task_id,user)
    def cancel(task):
        if task['status'] == 'processing':
            task.update(status='cancelled', stage='已取消')
        elif task.get('refinement', {}).get('status') == 'processing':
            task['refinement'] = dict(status='cancelled', stage='精修已取消')
    storage.mutate_reconstruction(task_id, cancel)
    return {'ok':True}


class RefineRequest(BaseModel):
    instruction: str = Field(min_length=2, max_length=400)
    mode: Literal['auto', 'fast', 'deep'] = 'auto'
    baseVersion: str | None = Field(default=None, pattern=r'^v[1-9][0-9]{0,2}$')
    visualReview: bool = False


@app.post('/api/models/{task_id}/refine', status_code=202)
def refine_model(task_id: str, body: RefineRequest, user=Depends(require_user)):
    from .agent_pipeline import artifacts_lock, run_refinement
    from .image_purifier import image_edit_configured
    from .interactive_refine import plan_instruction
    from .reconstruction_engine import CLOUD_ENGINES, agent_engine

    task = owned_task(task_id, user)
    if task.get('mode') != 'agentic' or task['status'] != 'success':
        raise HTTPException(409, '请选择已完成的智能体重建模型')
    instruction = body.instruction.strip()
    if len(instruction) < 2:
        raise HTTPException(422, '请描述要精修的部位')
    try:
        plan = plan_instruction(instruction, body.mode)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    if plan.route == 'deep':
        if task['resolvedEngine'] not in CLOUD_ENGINES or not image_edit_configured():
            raise HTTPException(503, '重绘精修需要已配置的云端 3D 引擎和图像编辑模型')
        try:
            agent_engine(task['resolvedEngine'])
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from None

    operation_id = uuid.uuid4().hex

    def reserve(data):
        if data.get('refinement', {}).get('status') == 'processing':
            raise HTTPException(409, '该模型已有一次精修进行中')
        source = body.baseVersion or data['currentVersion']
        if not any(version['id'] == source for version in data['versions']):
            raise HTTPException(404, '指定的模型版本不存在')
        sequence = data.get('versionSequence') or max(int(version['id'][1:]) for version in data['versions'])
        if len(data['versions']) >= 99 or sequence >= 999:
            raise HTTPException(409, '该任务已达到版本上限')
        data['versionSequence'] = sequence + 1
        data['refinement'] = dict(status='processing', stage='等待精修', progress=0, parentId=source,
                                  route=plan.route, operationId=operation_id, version=f'v{sequence + 1}')

    with artifacts_lock:
        data = storage.mutate_reconstruction(task_id, reserve)
        if data is None:
            raise HTTPException(404, '任务不存在')
        threading.Thread(target=run_refinement, args=(task_id, plan, instruction, operation_id, body.visualReview), daemon=True).start()
    return {'taskId': task_id, 'status': data['status'], 'refinement': data['refinement']}


@app.delete('/api/models/{task_id}')
def delete_task(task_id: str,user=Depends(require_user)):
    """彻底删除我的任务：上传图片、三维模型、浏览网格、热力图和数据库记录。"""
    from .agent_pipeline import artifacts_lock

    with artifacts_lock:
        return _delete_task(task_id, user)


def _delete_task(task_id, user):
    task = owned_task(task_id,user)
    if task['status']=='processing' or task.get('refinement', {}).get('status') == 'processing':
        raise HTTPException(409,'任务进行中，请先取消再删除')
    output_dir = Path(config.OUTPUT_DIR)
    # 精确文件名白名单，避免误删；只在产物目录内操作。
    file_names = [
        f'{task_id}.glb', f'{task_id}.preview.glb',
        f'{task_id}.heatmap.glb', f'{task_id}.jpg',
        f'.{task_id}.building.glb',
    ]
    removed_files = 0
    for name in file_names:
        target = output_dir / name
        if target.is_file():
            target.unlink()
            removed_files += 1
    image_dir = output_dir / f'{task_id}.images'
    if image_dir.is_dir():
        shutil.rmtree(image_dir)
    agent_dir = output_dir / f'{task_id}.agent'
    if agent_dir.is_dir():
        removed_files += sum(path.is_file() for path in agent_dir.iterdir())
        shutil.rmtree(agent_dir)
    storage.delete_reconstruction(task_id)
    return {'ok':True,'removedFiles':removed_files}


@app.get('/api/model/{task_id}')
def model(task_id: str, version: str | None = None, user=Depends(require_user)):
    task = owned_task(task_id,user)
    if task['status']!='success': raise HTTPException(409,task.get('error') or '模型尚未完成')
    if version is not None:
        from .agent_pipeline import select_model_version
        try:
            task = select_model_version(task, version)
        except FileNotFoundError:
            raise HTTPException(404, '模型版本文件不存在') from None
        if task is None:
            raise HTTPException(404, '模型版本不存在')
    return {k:v for k,v in task.items() if k!='owner_id'}


@app.get('/api/models')
def models(mode: str | None = None, summary: bool = False, user=Depends(require_user)):
    with storage.connect() as db:
        rows = db.execute('SELECT r.*,s.task_id AS saved FROM reconstructions r LEFT JOIN saved_models s ON s.task_id=r.id AND s.user_id=? WHERE r.owner_id=? ORDER BY r.created DESC',(user['id'],user['id'])).fetchall()
    items = [{**json.loads(row['data']), 'saved': bool(row['saved'])} for row in rows]
    if mode:
        items = [item for item in items if item.get('mode') == mode]
    if summary:
        return {'items': [
            {key: item.get(key) for key in ('taskId', 'created', 'status', 'currentVersion', 'saved')}
            | {'name': (item.get('porcelain') or {}).get('name', '上传器物')}
            for item in items
        ]}
    return {'items': items}


@app.post('/api/models/{task_id}/save')
def save_model(task_id: str,user=Depends(require_user)):
    task = owned_task(task_id,user)
    if task['status']!='success': raise HTTPException(409,'模型尚未完成')
    with storage.connect() as db: db.execute('INSERT OR IGNORE INTO saved_models VALUES(?,?,?)',(user['id'],task_id,time.time()))
    return {'ok':True}


@app.delete('/api/models/{task_id}/save')
def unsave_model(task_id: str,user=Depends(require_user)):
    owned_task(task_id,user)
    with storage.connect() as db: db.execute('DELETE FROM saved_models WHERE user_id=? AND task_id=?',(user['id'],task_id))
    return {'ok':True}


@app.get('/api/files/access')
def file_access(path: str,user=Depends(require_user)):
    """为原生 WebView 和普通浏览器签发短时、单文件访问地址。"""
    clean_path = urlparse(path).path
    match = re.fullmatch(r'/files/([0-9a-fA-F-]{36})/([^/]+)',clean_path)
    if not match: raise HTTPException(422,'文件地址无效')
    task_id,filename = match.groups()
    if filename not in _LEGACY_FILES and not _is_agent_asset(filename):
        raise HTTPException(422,'文件地址无效')
    owned_task(task_id,user)
    expires = int(time.time())+2*60*60
    ticket = f'{expires}.{_file_ticket(task_id,filename,expires)}'
    return {'url':f'/files/{task_id}/{filename}?ticket={ticket}'}


@app.get('/files/{task_id}/{filename}')
def model_file(task_id: str,filename: str,request: Request,ticket: str=''):
    user = current_user(request)
    if user:
        task = owned_task(task_id,user)
    elif _valid_file_ticket(task_id,filename,ticket):
        task = storage.reconstruction(task_id)
        if not task: raise HTTPException(404,'任务不存在')
    else:
        raise HTTPException(401,'请先登录')
    suffix = _LEGACY_FILES.get(filename)
    if suffix:
        path = Path(config.OUTPUT_DIR, f'{task_id}{suffix}')
        if filename != 'image.jpg' and task['status'] != 'success':
            raise HTTPException(404, '文件尚未生成')
    elif task.get('mode') in {'agentic', 'cloud-direct'} and _is_agent_asset(filename):
        path = Path(config.OUTPUT_DIR, f'{task_id}.agent', filename)
    else:
        raise HTTPException(404, '文件不存在')
    if not path.is_file():
        raise HTTPException(404, '文件尚未生成')
    mime = {'.jpg': 'image/jpeg', '.png': 'image/png', '.glb': 'model/gltf-binary'}[path.suffix]
    return FileResponse(path, media_type=mime, headers={'Cache-Control':'private, max-age=7200'})


_LEGACY_FILES = {'mesh.glb':'.glb', 'heatmap.glb':'.heatmap.glb', 'preview.glb':'.preview.glb', 'image.jpg':'.jpg'}


def _is_agent_asset(filename):
    from .agent_pipeline import ASSET_NAME
    return filename != 'evidence.png' and ASSET_NAME.fullmatch(filename) is not None


@app.get('/{page:path}',include_in_schema=False)
def frontend(page:str):
    dist=Path(__file__).resolve().parents[2]/'dist'
    target=(dist/page).resolve()
    if not target.is_relative_to(dist.resolve()):raise HTTPException(404,'页面不存在')
    entry = dist / 'index.html'
    if target == entry or not target.is_file() and page.split('/')[0] in ['', 'library', 'learning', 'auth', 'reconstruction', 'multiview', 'timeline', 'comparison', 'fingerprint', 'quality', 'engine-compare', 'ai-explain']:
        if entry.is_file():
            if os.getenv('QJQN_OFFLINE_DEMO') == '1':
                html = re.sub(r'<!--\s*QJQN_REMOTE_FONTS_START\s*-->.*?<!--\s*QJQN_REMOTE_FONTS_END\s*-->',
                              '', entry.read_text(encoding='utf-8'), flags=re.S)
                return HTMLResponse(html)
            return FileResponse(entry)
    if target.is_file():return FileResponse(target)
    raise HTTPException(404,'页面不存在')
