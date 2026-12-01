"""器见千年 API 与持久化重建任务。"""
import io
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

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
    task = storage.reconstruction(task_id)
    if task['status'] == 'cancelled': raise RuntimeError('任务已取消')
    owner = task.pop('owner_id'); task.update(values)
    storage.save_reconstruction(task_id,task,owner)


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
    if os.environ.get('QJQN_PRELOAD_MODELS','true').lower() not in {'0','false','no','off'}:
        from .reconstruction_engine import start_preload
        start_preload()


@app.get('/health')
def health():
    from .reconstruction_engine import status
    from .triposr_engine import selected_device
    engine_status = status()
    model_ready = engine_status.get('triposrModel',{}).get('status') == 'ready'
    return {'ok':True,'modelLoaded':MODEL_LOADED or model_ready,'device':selected_device(),
            'visionOptionalForReconstruction':True,**engine_status,**provider_status()}


@app.post('/api/reconstruct')
async def reconstruct(file: UploadFile=File(...),engine: str=Form(None),mouth: str=Form('auto'),height: str=Form(None),user=Depends(require_user)):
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
    from .reconstruction_engine import SINGLE_IMAGE_ENGINES
    requested = (engine or '').strip().lower() or None
    if requested == 'front':
        requested = 'auto'
    if requested and requested not in {'auto',*SINGLE_IMAGE_ENGINES}:
        raise HTTPException(400,'不支持的引擎：'+requested+'，可选 auto、'+'、'.join(SINGLE_IMAGE_ENGINES))
    if mouth not in {'auto', 'open', 'covered'}:
        raise HTTPException(422,'器口状态请选择自动判断、敞口或有盖／封闭')
    with storage.connect() as db:
        active = [json.loads(r[0]) for r in db.execute('SELECT data FROM reconstructions WHERE owner_id=?',(user['id'],))]
    if any(x['status']=='processing' for x in active): raise HTTPException(409,'已有重建任务进行中')
    task_id = str(uuid.uuid4())
    output = io.BytesIO(); image.save(output,format='JPEG',quality=94,subsampling=0)
    Path(config.OUTPUT_DIR,f'{task_id}.jpg').write_bytes(output.getvalue())
    storage.save_reconstruction(task_id,dict(taskId=task_id,status='processing',stage='等待处理',progress=0,created=time.time(),engine=requested or 'auto'),user['id'])
    threading.Thread(target=_run_task,args=(task_id,output.getvalue(),requested,mouth,height_cm),daemon=True).start()
    return {'taskId':task_id,'status':'processing','engine':requested or 'auto'}


@app.get('/api/task/{task_id}')
def task_status(task_id: str,user=Depends(require_user)):
    task = owned_task(task_id,user)
    return {key:task.get(key) for key in ('taskId','status','stage','progress','error')}


@app.delete('/api/task/{task_id}')
def cancel_task(task_id: str,user=Depends(require_user)):
    task = owned_task(task_id,user)
    if task['status']=='processing': update(task_id,status='cancelled',stage='已取消')
    return {'ok':True}


@app.delete('/api/models/{task_id}')
def delete_task(task_id: str,user=Depends(require_user)):
    """彻底删除我的任务：上传图片、三维模型、浏览网格、热力图和数据库记录。"""
    task = owned_task(task_id,user)
    if task['status']=='processing':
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
    storage.delete_reconstruction(task_id)
    return {'ok':True,'removedFiles':removed_files}


@app.get('/api/model/{task_id}')
def model(task_id: str,user=Depends(require_user)):
    task = owned_task(task_id,user)
    if task['status']!='success': raise HTTPException(409,task.get('error') or '模型尚未完成')
    return {k:v for k,v in task.items() if k!='owner_id'}


@app.get('/api/models')
def models(user=Depends(require_user)):
    with storage.connect() as db:
        rows = db.execute('SELECT r.*,s.task_id AS saved FROM reconstructions r LEFT JOIN saved_models s ON s.task_id=r.id AND s.user_id=? WHERE r.owner_id=? ORDER BY r.created DESC',(user['id'],user['id'])).fetchall()
    return {'items':[{**json.loads(row['data']),'saved':bool(row['saved'])} for row in rows]}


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
    match = re.fullmatch(r'/files/([0-9a-fA-F-]{36})/(mesh\.glb|heatmap\.glb|preview\.glb|image\.jpg)',clean_path)
    if not match: raise HTTPException(422,'文件地址无效')
    task_id,filename = match.groups()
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
    suffix = {'mesh.glb':'.glb','heatmap.glb':'.heatmap.glb','preview.glb':'.preview.glb','image.jpg':'.jpg'}.get(filename)
    if not suffix: raise HTTPException(404,'文件不存在')
    path = Path(config.OUTPUT_DIR,f'{task_id}{suffix}')
    if not path.is_file() or (filename!='image.jpg' and task['status']!='success'): raise HTTPException(404,'文件尚未生成')
    return FileResponse(path,media_type='image/jpeg' if filename=='image.jpg' else 'model/gltf-binary',headers={'Cache-Control':'private, max-age=7200'})


@app.get('/{page:path}',include_in_schema=False)
def frontend(page:str):
    dist=Path(__file__).resolve().parents[2]/'dist'
    target=(dist/page).resolve()
    if not target.is_relative_to(dist.resolve()):raise HTTPException(404,'页面不存在')
    if target.is_file():return FileResponse(target)
    if page.split('/')[0] in ['','library','learning','auth','reconstruction','multiview','timeline','comparison','fingerprint','quality','engine-compare','ai-explain'] and (dist/'index.html').is_file():
        return FileResponse(dist/'index.html')
    raise HTTPException(404,'页面不存在')
