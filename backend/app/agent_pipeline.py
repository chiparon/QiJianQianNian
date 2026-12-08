"""Porcelain-Agent3D orchestration, version storage and publication."""
import io
import logging
import re
import threading
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from . import config, storage
from .front_surface import FrontSurface
from .image_purifier import _decode, _foreground, cloud_front, encode_image, image_edit_configured, measure_paired_depth, purify, synthesize, view_grid
from .interactive_refine import normalize_scene, refine_scene, regularize_round_vessel
from .morphology import measure_profile
from .providers import ProviderError, provider_status
from .quality import eligible_round_vessel, remove_dangling_triangles, round_vessel_metrics, round_vessel_sections
from .reconstruction_engine import CLOUD_ENGINES, agent_engine, multiview_transport, reconstruct, reconstruct_cloud
from .render_critic import review
from .uncertainty import build_report, compute_coarse_shape, make_heatmap_mesh, orient_engine_mesh, reduce_faces, straighten_vessel, vertex_uncertainty
from .vision_diagnose import diagnose, record_capture_evidence, record_glaze_evidence

logger = logging.getLogger(__name__)
artifacts_lock = threading.RLock()
_workers = threading.BoundedSemaphore(2)
ASSET_NAME = re.compile(r'(?:diagnosed\.jpg|evidence\.png|side-original\.jpg|side-purified\.png|v[1-9][0-9]{0,3}(?:\.glb|\.(?:heatmap\.glb|purified\.png|views_grid\.png|render_(?:4view|top)\.png|(?:right|back|left)\.jpg)))')


class TaskInactive(RuntimeError):
    pass


def artifact_dir(task_id):
    return Path(config.OUTPUT_DIR, f'{task_id}.agent')


def _work_active(task, refine):
    if not task:
        return False
    if refine:
        pending = task.get('refinement', {})
        return task['status'] == 'success' and pending.get('status') == 'processing' and pending.get('operationId') == refine
    return task['status'] == 'processing'


def _write(task_id, filename, data, refine=False):
    with artifacts_lock:
        if not _work_active(storage.reconstruction(task_id), refine):
            raise TaskInactive()
        folder = artifact_dir(task_id)
        folder.mkdir(exist_ok=True)
        path = folder / filename
        try:
            temporary = path.with_suffix(path.suffix + '.tmp')
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return f'/files/{task_id}/{filename}'


def _change(task_id, refine=False, *, trace=None, stage=None, progress=None, **values):
    def mutate(task):
        if not _work_active(task, refine):
            return False
        target = task['refinement'] if refine else task
        if stage:
            target['stage'] = stage
        if progress is not None:
            target['progress'] = max(progress, target.get('progress', 0))
        if trace:
            task.setdefault('agentTrace', []).append({'at': time.time(), **trace})
        task.update(values)
        return True

    result = storage.mutate_reconstruction(task_id, mutate)
    if result is None:
        raise TaskInactive()
    return result


def _trace(task_id, agent, stage, percent, summary, *, refine=False, version=None, **details):
    _change(
        task_id, refine, stage=stage, progress=percent,
        trace={'agent': agent, 'stage': stage, 'summary': summary, 'version': version, **details},
    )


def _surface(image):
    return FrontSurface(image, np.asarray(image.getchannel('A')) > 128)


def _paired_reference(task_id, original, side_photo, front, front_method, diagnosis, task):
    _change(task_id, stage='核验正面和侧面照片比例', progress=31)
    result = {'originalUrl': _write(task_id, 'side-original.jpg', side_photo), 'source': 'unverified',
              'hint': task.get('depthWidthRatioHint')}
    side = None
    try:
        if original == side_photo:
            raise ValueError('两张照片内容相同，请补充与正面相差约 90° 的照片')
        side, method, _, _, side_cut = purify(side_photo, diagnose(side_photo, use_vision=False))
        result.update(purifiedUrl=_write(task_id, 'side-purified.png', encode_image(side, 'PNG')),
                      frontMethod=front_method, sideMethod=method, reflectionCut=side_cut)
        if front is None:
            raise ValueError('正面照片没有通过轮廓核验')
        measured = measure_paired_depth(front, side)
        override = task.get('depthWidthRatioOverride')
        result.update(**measured, measuredRatio=measured['ratio'])
        result.update(ratio=override if override is not None else measured['ratio'],
                      source='manual' if override is not None else 'photo-pair')
    except ValueError as exc:
        result['warning'] = f'侧面测算未通过，继续使用正面图。{exc}'
        side = None
    record_capture_evidence(diagnosis, task.get('captureRisks', ()), result)
    _change(task_id, diagnosis=diagnosis)
    return side


def _references(task_id, version, original, diagnosis, engine, multiview, instruction=None, refine=False, *,
                manual_cut=None, side_photo=None, task=None):
    cloud = engine in CLOUD_ENGINES
    _change(task_id, refine, stage='提取器物前景', progress=18)
    front, method, edited, warnings, cut = purify(original, diagnosis, cloud=cloud, instruction=instruction, manual_cut=manual_cut)
    purified = _write(task_id, f'{version}.purified.png', encode_image(front, 'PNG'), refine)
    _trace(task_id, 'purify', '领域净化', 30, f'{method} 前景 · ' + ('AI 编辑参考图' if edited else '保留照片前景'),
           refine=refine, version=version, imageUrl=purified, warnings=warnings, reflectionCut=cut)
    views, hosted, urls = {}, {}, {}
    side = None
    if side_photo is not None:
        measured_front, measured_method = front, method
        if edited:
            try:
                measured_front, measured_method, *_ = purify(original, diagnosis, manual_cut=manual_cut)
            except ValueError:
                measured_front, measured_method = None, None
        side = _paired_reference(task_id, original, side_photo, measured_front, measured_method, diagnosis, task)
    transport = multiview_transport(engine)
    if engine == 'dgx' and side is None:
        raise ValueError('DGX 需要通过净化的正面和右侧面照片')
    if side is not None and transport == 'inline' and (multiview or engine == 'dgx'):
        views = {'right': encode_image(side, 'PNG') if engine == 'dgx' else cloud_front(side)}
        urls = {'right': diagnosis['sideEvidence']['purifiedUrl']}
        _trace(task_id, 'multiview', '多视角约束', 39, '正面与 90° 侧面实拍参与出模', version=version, refine=refine)
    elif side_photo is not None:
        pair = diagnosis['sideEvidence']
        reason = f"引擎使用单张正面图出模，侧图用于厚宽比校准（{pair['ratio']:.2f}）" if side is not None else pair['warning']
        _trace(task_id, 'multiview', '多视角约束', 39, reason, version=version, refine=refine)
    elif transport and multiview and image_edit_configured():
        _change(task_id, refine, stage='合成侧背参考图', progress=34)
        try:
            views, hosted = synthesize(front, diagnosis, instruction)
            if transport == 'hosted' and set(hosted) != set(views):
                raise ProviderError('TokenHub 辅助视图缺少可直接访问的托管链接')
        except ProviderError:
            if instruction:
                raise
            views, hosted = {}, {}
            _trace(task_id, 'multiview', '多视角约束', 37, '参考图生成失败，改用单图路由', version=version, refine=refine)
        if views:
            urls = {angle: _write(task_id, f'{version}.{angle}.jpg', data, refine) for angle, data in views.items()}
            grid = _write(task_id, f'{version}.views_grid.png', encode_image(view_grid(front, views), 'PNG'), refine)
            _trace(task_id, 'multiview', '多视角约束', 39, '已合成右、背、左参考图，均来自模型推断',
                   version=version, refine=refine, imageUrl=grid)
    else:
        reason = '本地引擎使用正面参考' if not cloud else '当前仅使用正面参考'
        if cloud and multiview:
            reason = ('当前云端入口尚未配置辅助视图托管，使用正面参考'
                      if not transport else '图像生成服务未配置，使用正面参考')
        _trace(task_id, 'multiview', '多视角约束', 39, reason, version=version, refine=refine)
    return front, hosted if transport == 'hosted' else views, {
        'purifiedImageUrl': purified, 'multiviewUrls': urls,
        'purificationMethod': method, 'editedFront': edited, 'reflectionCut': cut,
    }


def _generate(task_id, version, engine, front, views, raw=None, refine=False, diagnosis=None):
    def progress(stage, value):
        _change(task_id, refine, stage=stage, progress=42 + round(value * .33))

    _trace(task_id, 'generate', '3D 生成', 42, f'{engine} · ' + ('多视角参考' if views else '单张正面图'),
           version=version, refine=refine)
    if engine == 'dgx':
        from tempfile import TemporaryDirectory
        from .dgx_engine import reconstruct_to
        from .external_model import import_external_scene
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'inference.glb'
            reconstruct_to(path, encode_image(front, 'PNG'), views, progress)
            scene, stats = import_external_scene(path, lambda s, v: progress(s, 75 + v // 4))
            _change(task_id, refine, importStats=stats)
            return scene
    if engine in CLOUD_ENGINES:
        glb = reconstruct_cloud(raw if raw is not None else cloud_front(front), progress, engine, views)
        scene = trimesh.load_scene(file_obj=io.BytesIO(glb), file_type='glb', process=False)
        return normalize_scene(scene)
    surface = _surface(front)
    if engine == 'silhouette':
        mesh = reduce_faces(surface.build_mesh(), ideal=45_000)
    else:
        if raw is not None:
            engine_input = raw
        elif engine == 'hunyuan':
            # Keep the validated alpha mask instead of segmenting a flattened reference again.
            engine_input = encode_image(front.crop(front.getbbox()), 'PNG')
        else:
            engine_input = cloud_front(front)
        mesh, _ = reconstruct(engine_input, progress, engine=engine)
        mesh = straighten_vessel(orient_engine_mesh(mesh, engine))
    mesh = normalize_scene(trimesh.Scene(mesh)).dump()[0]
    if engine != 'silhouette':
        aligned = surface.align_mesh(mesh)
        if aligned is not None:
            mesh = aligned
        mesh = reduce_faces(mesh)
    # Collapse can leave zero-area triangles that make a closed mesh appear non-manifold.
    # Clear them before UV seams are created, without filling original openings.
    mesh.merge_vertices()
    valid_faces = mesh.nondegenerate_faces() & mesh.unique_faces()
    if not valid_faces.all():
        mesh.update_faces(valid_faces)
        mesh.remove_unreferenced_vertices()
    mesh = remove_dangling_triangles(mesh)
    return surface.texture_scene(mesh, diagnosis) if diagnosis is not None else trimesh.Scene(surface.texture(mesh))


def _critique(task_id, version, scene, evidence_surface, diagnosis, engine, original, refine, *, use_vision,
              geometry_note=None):
    _change(task_id, refine, stage='渲染俯视图与四视图并核对质量', progress=83)
    assessment, quality, grid, mesh, evidence = review(
        scene, evidence_surface, diagnosis, engine, original, use_vision=use_vision,
        allow_redraw=engine in CLOUD_ENGINES and image_edit_configured(),
    )
    if geometry_note:
        assessment['note'] = geometry_note
    grid_url = _write(task_id, f'{version}.render_4view.png', encode_image(grid, 'PNG'), refine)
    top_url = None
    if (top := grid.info.get('topView')) is not None:
        top_url = _write(task_id, f'{version}.render_top.png', encode_image(top, 'PNG'), refine)
    _trace(task_id, 'critic', '联合质检', 92, f"{assessment['score']:.1f} 分 · {assessment['note']}",
           version=version, refine=refine, imageUrl=grid_url, topViewUrl=top_url, defects=assessment['defects'])
    return assessment, quality, grid_url, mesh, evidence


def _publish_version(task_id, version, parent, source, scene, assessed, references, started, refine=False, instruction=None):
    assessment, quality, grid_url, mesh, evidence = assessed
    if storage.reconstruction(task_id).get('importStats', {}).get('optimized'):
        from .external_model import optimize_browse_textures

        optimize_browse_textures(scene)
    model_url = _write(task_id, f'{version}.glb', scene.export(file_type='glb'), refine)
    heatmap_url = _write(task_id, f'{version}.heatmap.glb', make_heatmap_mesh(mesh, evidence).export(file_type='glb'), refine)
    record = {
        'id': version, 'parentId': parent, 'source': source, 'instruction': instruction,
        'modelUrl': model_url, 'heatmapUrl': heatmap_url, 'renderUrl': grid_url,
        'assessment': assessment, 'quality': quality, 'elapsedMs': round((time.monotonic() - started) * 1000),
        **references,
    }
    if (artifact_dir(task_id) / f'{version}.render_top.png').is_file():
        record['topViewUrl'] = f'/files/{task_id}/{version}.render_top.png'
    record['geometry'] = _describe_geometry(mesh, evidence, record['elapsedMs'], storage.reconstruction(task_id))
    if not refine:
        task = storage.reconstruction(task_id)
        _change(task_id, versions=[*task['versions'], record])
    return record


def _describe_geometry(mesh, evidence, elapsed, task):
    from .main import _fingerprint_of

    shape = compute_coarse_shape(mesh)
    params = measure_profile(shape)
    measured = None
    if height := task.get('inputHeightCm'):
        measured = dict(
            heightCm=height, heightSource='input', mouthCm=round(params['mouthDiameter'] * height / 30, 1),
            bellyCm=round(params['maxBellyDiameter'] * height / 30, 1),
            footCm=round(params['footDiameter'] * height / 30, 1), bellyPosition=params['bellyPosition'],
            unit='厘米（按输入的通高换算）', method='重建网格比例按输入通高标定',
        )
    report = build_report(mesh, evidence, elapsed)
    if task['resolvedEngine'] in CLOUD_ENGINES:
        report['note'] = '可观测性按表面朝向估算；单张原图只提供正面证据，合成视图和背面材质均为推断。'
    elif task['resolvedEngine'] == 'dgx':
        report['note'] = '几何使用上传的多视角；材质由 2.1 Paint 推断。热力图仍按正面朝向估算，并非多视角测量误差。'
    elif task['resolvedEngine'] == 'external-glb':
        report['note'] = '可观测性按表面朝向估算。模型的几何和材质来自导入文件，热力图为观察角度的启发式提示。'
    return dict(shape=shape, params=params, measured=measured, report=report, fingerprint=_fingerprint_of(params))


def version_geometry(task, record):
    if geometry := record.get('geometry'):
        return geometry
    mesh = trimesh.load_scene(artifact_dir(task['taskId']) / f"{record['id']}.glb", process=False).to_geometry()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return _describe_geometry(mesh, vertex_uncertainty(mesh), record.get('elapsedMs', 0), task)


def select_model_version(task, version):
    record = next((item for item in task.get('versions', []) if item['id'] == version), None)
    if record is None:
        return None
    if version == task['currentVersion']:
        return {**task, 'selectedVersion': version}
    geometry = version_geometry(task, record)
    fields = {key: record.get(key) for key in ('modelUrl', 'heatmapUrl', 'quality', 'assessment', 'purifiedImageUrl', 'multiviewUrls')}
    porcelain = {**task['porcelain'], 'modelUrl': record['modelUrl'], 'quality': record['quality'],
                 **{key: geometry[key] for key in ('shape', 'params', 'measured', 'fingerprint')}}
    if task['resolvedEngine'] == 'external-glb' and not task.get('originalImageUrl'):
        porcelain['imageUrl'] = record['renderUrl']
    return {**task, **fields, 'porcelain': porcelain, 'selectedVersion': version, 'previewUrl': None,
            'shape': geometry['shape'], 'report': geometry['report'], 'measured': geometry['measured']}


def _publish_current(task_id, record, assessed, task, diagnosis, elapsed, refine=False):
    _, quality, _, mesh, evidence = assessed
    geometry = record.get('geometry') or _describe_geometry(mesh, evidence, elapsed, task)
    shape, params, measured = (geometry[key] for key in ('shape', 'params', 'measured'))
    cloud = task['resolvedEngine'] in CLOUD_ENGINES
    method = '云端原图直出 · PBR 请求' if task['mode'] == 'cloud-direct' else (
        '智能体云端三维重建 · PBR 请求' if cloud else '智能体本地重建 · 正面照片投影')
    if task['resolvedEngine'] == 'external-glb':
        method = '外部 GLB · 本地优化与质检'
    if task['resolvedEngine'] == 'dgx':
        method = 'DGX · Hunyuan3D-2mv 多视角几何 + Hunyuan3D-2.1 PBR'
    name = diagnosis['type'] if diagnosis['type'] != '未知' else '上传器物'
    display_name = (task.get('porcelain', {}).get('name') if refine else None) or name
    parts = [
        dict(id=key, name=label, yMin=low * 30, yMax=high * 30, formDescription='', history='', knowledge='')
        for key, label, low, high in (
            ('foot', '器足', 0, .12), ('mouth', '器口', .92, 1), ('neck', '器颈', .75, .92),
            ('decoration', '纹饰区域', .45, .60), ('body', '器身', .12, .75),
        )
    ]
    porcelain = dict(
        id=task_id, name=display_name, dynasty='unknown', dynastyName='年代未定', period='', category=diagnosis['category'],
        summary=diagnosis['summary'], description=diagnosis['summary'], history='', parts=parts, sources=[],
        formFeatures=diagnosis['features'], decorationFeatures=diagnosis['decorationFeatures'], craftFeatures=[],
        shape=shape, params=params, measured=measured, modelMethod=method, fingerprint=geometry['fingerprint'],
        imageUrl=record['renderUrl'] if task['resolvedEngine'] == 'external-glb' and not task.get('originalImageUrl')
                 else f'/files/{task_id}/image.jpg', modelUrl=record['modelUrl'], quality=quality,
        glaze=dict(color='#ede5d3', roughness=.38, metalness=.05, clearcoat=.5, decoration='plain'),
    )
    report = {**geometry['report'], 'elapsedMs': int(elapsed)}
    values = dict(
        status='success', stage='完成', progress=100, currentVersion=record['id'], porcelain=porcelain,
        recognition={**diagnosis, 'type': name, 'note': diagnosis['summary']}, report=report, shape=shape,
        note=method, quality=quality, assessment=record['assessment'], measured=measured,
        **{key: record.get(key) for key in ('modelUrl', 'heatmapUrl', 'purifiedImageUrl', 'multiviewUrls')},
    )
    if refine:
        values['versions'] = [*task['versions'], record]
        values['refinement'] = {'status': 'success', 'version': record['id'],
                                'parentId': record['parentId'], 'progress': 100, 'stage': '精修完成'}
    _change(task_id, refine, **values)


def _better(candidate, best):
    current, previous = candidate['assessment'], best['assessment']
    if current['critical'] != previous['critical']:
        return not current['critical']
    if current['basis'] != previous['basis']:
        return current['geometryScore'] > previous['geometryScore']
    return current['score'] > previous['score']


def _calibrate_from_side(task_id, scene, base, assessed, refs, evidence_surface, diagnosis, engine, original_image):
    evidence = diagnosis.get('sideEvidence', {})
    target = evidence.get('ratio')
    measured = base['assessment']['measurements']['depthRatio']
    if not evidence:
        return None
    if target is None or target >= .78 or measured is None or measured - target <= .15:
        reason = ('侧图厚宽比未通过核验' if target is None else '双图未显示需要压薄的差异')
        _trace(task_id, 'calibrate', '侧图厚度校准', 94, f'{reason}，保留原始厚度')
        return None
    started = time.monotonic()
    version = 'v2'
    try:
        candidate = refine_scene(scene, {'depth': target / measured})
        checked = _critique(task_id, version, candidate, evidence_surface, diagnosis, engine, original_image, False,
                            use_vision=False, geometry_note='以侧面照片检查腹部厚度')
        actual = checked[0]['measurements']['depthRatio']
        if actual is None or abs(actual - target) >= abs(measured - target):
            raise ValueError('校准后未更贴合侧面证据')
        if assessed[3].is_watertight and not checked[3].is_watertight:
            raise ValueError('校准会破坏水密网格')
    except ValueError as exc:
        _trace(task_id, 'calibrate', '侧图厚度校准', 94, f'{exc}，已保留初版')
        return None
    detail = {'before': measured, 'target': target, 'after': actual}
    _trace(task_id, 'calibrate', '侧图厚度校准', 94,
           f'腹部厚宽比 {measured:.2f} → {actual:.2f}，双图目标 {target:.2f}，保留颈口', version=version)
    record = _publish_version(task_id, version, base['id'], 'side-calibrated', candidate, checked,
                              {**refs, 'sideCalibration': detail}, started)
    return candidate, record, checked


def _repair_mouth(task_id, scene, base, refs, evidence_surface, diagnosis, engine, original_image):
    actions = {key: value for key, value in base['assessment']['actions'].items() if key in {'mouth', 'cavity'}}
    # Provider-generated geometry needs a positive mouth observation before automatic indentation.
    if (engine in CLOUD_ENGINES or engine == 'dgx') and 'open' not in (diagnosis.get('mouthMode'), diagnosis.get('mouthObservation')):
        actions.pop('mouth', None)
    if not actions:
        return None
    instruction = '安全打开瓶口' if 'mouth' in actions else '清理瓶口内部拉丝'
    version = f"v{int(base['id'][1:]) + 1}"
    started = time.monotonic()
    try:
        candidate = refine_scene(scene, actions, diagnosis=diagnosis)
        checked = _critique(task_id, version, candidate, evidence_surface, diagnosis, engine, original_image, False,
                            use_vision=False, geometry_note='局部开腔与内腔材质复核')
        metrics = checked[0]['measurements']
        if metrics['mouthState'] != 'open' or checked[0]['actions'].keys() & actions.keys():
            raise ValueError('俯视复核未确认修复有效')
    except (ValueError, OSError) as exc:
        _trace(task_id, 'retry', '器口安全复核', 94, f'{exc}，保留原版')
        return None
    _trace(task_id, 'retry', '器口自动修复', 94, instruction, version=version)
    record = _publish_version(task_id, version, base['id'], 'auto', candidate, checked, refs, started)
    return candidate, record, checked


def _regularize_round(task_id, scene, base, assessed, refs, evidence_surface, diagnosis, engine, original_image):
    eligible = eligible_round_vessel(assessed[3], evidence_surface, diagnosis)
    if eligible is None:
        return None
    sections, before = eligible
    version = f"v{int(base['id'][1:]) + 1}"
    started = time.monotonic()
    try:
        candidate = regularize_round_vessel(scene, sections)
        checked = _critique(task_id, version, candidate, evidence_surface, diagnosis, engine, original_image, False,
                            use_vision=False, geometry_note='无附件圆器 · 肩部与口沿轴对称复核')
        corrected = round_vessel_sections(checked[3])
        if corrected is None:
            raise ValueError('规整后未取得有效截面')
        after = round_vessel_metrics(corrected)
        defect_keys = ('shoulderRoundError', 'shoulderOffset', 'rimRoundError')
        if (sum(after[key] for key in defect_keys) >= sum(before[key] for key in defect_keys) * .93
                or any(after[key] > before[key] + .04 for key in defect_keys)):
            raise ValueError('规整后未通过肩部和口沿改善复核')
        if checked[1]['items']['silhouette']['score'] < assessed[1]['items']['silhouette']['score'] - 6:
            raise ValueError('规整影响正面轮廓')
    except (ValueError, OSError) as exc:
        _trace(task_id, 'round', '圆器规整复核', 94, f'{exc}，保留原版')
        return None
    detail = {'before': before, 'after': after}
    _trace(task_id, 'round', '无附件圆器规整', 94,
           f"肩部圆度误差 {before['shoulderRoundError']:.1%} → {after['shoulderRoundError']:.1%}，保留器足与开口",
           version=version)
    record = _publish_version(task_id, version, base['id'], 'auto', candidate, checked,
                              {**refs, 'roundRegularization': detail}, started)
    return candidate, record, checked


def run_pipeline(task_id, original, baseline=False, side_photo=None, extra_views=None):
    started = time.monotonic()
    try:
        with _workers:
            task = storage.reconstruction(task_id)
            if not _work_active(task, False):
                return
            engine = task['resolvedEngine']
            cloud = engine in CLOUD_ENGINES
            use_vision = engine != 'silhouette' and provider_status()['visionConfigured'] and not (baseline and cloud)
            _change(task_id, stage='审查器型与图像干扰', progress=5)
            diagnosis = diagnose(original, use_vision=use_vision)
            diagnosis['mouthMode'] = task.get('mouthMode', 'auto')
            record_capture_evidence(diagnosis, task.get('captureRisks', ()))
            if task.get('shapePrior') == 'flat':
                diagnosis.update(flatProfile=True, axisSymmetric=False, depthRatio=diagnosis['depthRatio'] or .33)
                diagnosis['summary'] += '。按上传者选择加入扁平器型先验。'
            original_url = _write(task_id, 'diagnosed.jpg', original)
            _change(task_id, diagnosis=diagnosis, originalImageUrl=original_url)
            _trace(task_id, 'diagnose', '视觉诊断', 15, diagnosis['summary'], imageUrl=original_url)
            original_image = Image.open(io.BytesIO(original)).convert('RGB')
            front, views, refs = None, {}, {}
            manual_cut = task.get('reflectionCutOverride')
            if not baseline:
                front, views, refs = _references(task_id, 'v1', original, diagnosis, engine, task['enableMultiview'],
                                                manual_cut=manual_cut, side_photo=side_photo, task=task)
                if engine == 'dgx':
                    for angle, photo in (extra_views or {}).items():
                        rgba = purify(photo, diagnose(photo, use_vision=False))[0]
                        views[angle] = encode_image(rgba, 'PNG')
                        refs['multiviewUrls'][angle] = _write(task_id, f'v1.{angle}.jpg', cloud_front(rgba))
                    refs['observedViews'] = ['front', *views]
                if refs.get('reflectionCut'):
                    diagnosis['hasReflection'] = True
                    _change(task_id, diagnosis=diagnosis)
            elif not cloud:
                front, _, warnings, _ = _foreground(_decode(original))
                reference = _write(task_id, 'v1.purified.png', encode_image(front, 'PNG'))
                refs = {'purifiedImageUrl': reference, 'multiviewUrls': {}, 'purificationMethod': '原图输入',
                        'editedFront': False, 'reflectionCut': None}
                _trace(task_id, 'purify', '原图基线', 30, '模型接收未裁切原图，保留引擎默认分割',
                       version='v1', imageUrl=reference, warnings=warnings)
            try:
                evidence_front = purify(original, diagnosis, manual_cut=manual_cut)[0] if refs.get('editedFront') or baseline else front
            except ValueError:
                # A generated reference cannot serve as photographic evidence.
                evidence_front = None
            if evidence_front is not None:
                _write(task_id, 'evidence.png', encode_image(evidence_front, 'PNG'))
            evidence_surface = _surface(evidence_front) if evidence_front is not None else None
            if evidence_surface is not None and not cloud:
                record_glaze_evidence(diagnosis, evidence_surface.glaze)
                _change(task_id, diagnosis=diagnosis)
            try:
                scene = _generate(task_id, 'v1', engine, front, views, raw=original if baseline else None, diagnosis=diagnosis)
            except ProviderError as exc:
                if baseline or not cloud or task['engine'] != 'auto':
                    raise
                engine = agent_engine('auto', allow_cloud=False)
                cloud = False
                use_vision = False
                task['resolvedEngine'] = engine
                _change(task_id, resolvedEngine=engine)
                _trace(task_id, 'generate', '本地兜底', 70, f'{str(exc)[:120]}，转用 {engine}')
                refs = {**refs, 'multiviewUrls': {}}
                scene = _generate(task_id, 'v1', engine, front, {}, diagnosis=diagnosis)
            assessed = _critique(task_id, 'v1', scene, evidence_surface, diagnosis, engine, original_image, False, use_vision=use_vision)
            best = _publish_version(task_id, 'v1', None, 'initial', scene, assessed, refs, started)
            best_assessed = assessed
            calibrated = _calibrate_from_side(task_id, scene, best, assessed, refs, evidence_surface, diagnosis, engine, original_image)
            if calibrated:
                scene, best, best_assessed = calibrated
            rounded = None if baseline or cloud else _regularize_round(
                task_id, scene, best, best_assessed, refs, evidence_surface, diagnosis, engine, original_image)
            if rounded:
                scene, best, best_assessed = rounded
            mouth_edit = None if baseline else _repair_mouth(task_id, scene, best, refs, evidence_surface, diagnosis, engine, original_image)
            if mouth_edit:
                scene, best, best_assessed = mouth_edit
            parent = best
            next_version = int(best['id'][1:]) + 1
            for index in range(task['maxRefineRounds']):
                assessment = parent['assessment']
                if assessment['score'] >= 85 and not assessment['critical']:
                    break
                actions, redraw = assessment['actions'], assessment['redraw']
                actions = {key: value for key, value in actions.items() if key not in {'mouth', 'cavity'}}
                if not actions and not redraw:
                    _trace(task_id, 'retry', '自动返工', 95, '未找到可执行的修正动作，保留已有版本')
                    break
                version = f'v{index + next_version}'
                turn_started = time.monotonic()
                _trace(task_id, 'retry', '自动返工', 94, '按质检缺陷生成候选版本', version=version,
                       defects=assessment['defects'])
                try:
                    if redraw:
                        front, views, refs = _references(task_id, version, original, diagnosis, engine, task['enableMultiview'], redraw, manual_cut=manual_cut)
                        scene = _generate(task_id, version, engine, front, views, diagnosis=diagnosis)
                    if actions:
                        scene = refine_scene(scene, actions)
                    assessed = _critique(task_id, version, scene, evidence_surface, diagnosis, engine, original_image, False, use_vision=use_vision)
                    parent = _publish_version(task_id, version, parent['id'], 'auto', scene, assessed, refs, turn_started)
                except (ValueError, ProviderError, OSError) as exc:
                    _trace(task_id, 'retry', '自动返工', 95, f'候选版本生成失败，保留已有版本。{str(exc)[:120]}', version=version)
                    break
                target = diagnosis.get('sideEvidence', {}).get('ratio')
                actual = parent['assessment']['measurements']['depthRatio']
                previous = best['assessment']['measurements']['depthRatio']
                respects_side = not calibrated or (actual is not None and abs(actual - target) <= abs(previous - target) + .03)
                mouth_metrics = parent['assessment']['measurements']
                respects_mouth = not mouth_edit or (mouth_metrics['mouthState'] == 'open'
                                                    and 'cavity' not in parent['assessment']['actions'])
                if respects_side and respects_mouth and _better(parent, best):
                    best, best_assessed = parent, assessed
            _publish_current(task_id, best, best_assessed, task, diagnosis, (time.monotonic()-started)*1000)
    except TaskInactive:
        pass
    except Exception as exc:
        _fail(task_id, exc)


def run_import(task_id, original, path, name):
    from .external_model import import_external_scene

    started = time.monotonic()
    try:
        with _workers:
            if not _work_active(storage.reconstruction(task_id), False):
                return
            _trace(task_id, 'import', '外部模型导入', 8, '正在读入 GLB 并检查内嵌材质', version='v1')
            scene, stats = import_external_scene(path, lambda stage, progress: _change(task_id, stage=stage, progress=progress))
            task = storage.reconstruction(task_id)
            diagnosis = diagnose(original, use_vision=False)
            diagnosis.update(type=name, category='瓷器', summary='外部 GLB 导入，依据模型几何进行本地质检。')
            if task.get('shapePrior') == 'flat':
                diagnosis.update(flatProfile=True, axisSymmetric=False, depthRatio=.38)
            refs = dict(purifiedImageUrl=None, multiviewUrls={}, editedFront=False, reflectionCut=None)
            original_image = None
            evidence = None
            if original is not None:
                original_image = _decode(original)
                original_url = _write(task_id, 'diagnosed.jpg', original)
                _change(task_id, originalImageUrl=original_url)
                try:
                    front, method, _, warnings, cut = purify(original, diagnosis)
                except ValueError as exc:
                    _trace(task_id, 'purify', '领域净化', 75, '配对照片仅保留供查看', warnings=[str(exc)])
                else:
                    asset = encode_image(front, 'PNG')
                    purified = _write(task_id, 'v1.purified.png', asset)
                    _write(task_id, 'evidence.png', asset)
                    evidence = _surface(front)
                    refs.update(purifiedImageUrl=purified, purificationMethod=method, reflectionCut=cut)
                    _trace(task_id, 'purify', '领域净化', 75, f'{method} · 配对照片作为几何参考',
                           version='v1', imageUrl=purified, warnings=warnings, reflectionCut=cut)
            _change(task_id, diagnosis=diagnosis)
            if stats['optimized']:
                from .external_model import optimize_browse_textures

                optimize_browse_textures(scene)
            _trace(task_id, 'import', '外部模型导入', 78, '已归一化坐标并整理网格与贴图', version='v1')
            assessed = _critique(task_id, 'v1', scene, evidence, diagnosis, 'external-glb', original_image, False,
                                 use_vision=False, geometry_note='外部 GLB 的本地几何与材质质检')
            record = _publish_version(task_id, 'v1', None, 'imported', scene, assessed, refs, started)
            stats.update(browseBytes=(artifact_dir(task_id) / 'v1.glb').stat().st_size,
                         browseFaces=len(assessed[3].faces), browseWatertight=bool(assessed[3].is_watertight))
            _change(task_id, importStats=stats)
            _publish_current(task_id, record, assessed, storage.reconstruction(task_id), diagnosis,
                             (time.monotonic() - started) * 1000)
    except TaskInactive:
        pass
    except Exception as exc:
        _fail(task_id, exc)
    finally:
        path.unlink(missing_ok=True)


def run_refinement(task_id, plan, instruction, operation_id, visual_review=False):
    started = time.monotonic()
    try:
        with _workers:
            task = storage.reconstruction(task_id)
            if not _work_active(task, operation_id):
                return
            route, actions = plan.route, plan.actions
            engine, diagnosis = task['resolvedEngine'], task['diagnosis']
            parent = next(record for record in task['versions'] if record['id'] == task['refinement']['parentId'])
            version = task['refinement']['version']
            _trace(task_id, 'refine', '人机精修', 12, '本地几何快修' if route == 'fast' else '定向重绘并重新生成',
                   refine=operation_id, version=version)
            refs = {key: parent.get(key) for key in ('purifiedImageUrl', 'multiviewUrls', 'purificationMethod', 'editedFront', 'reflectionCut')}
            original_path = Path(config.OUTPUT_DIR, f'{task_id}.jpg')
            original = original_path.read_bytes() if original_path.is_file() else None
            original_image = Image.open(io.BytesIO(original)).convert('RGB') if original is not None else None
            evidence_file = artifact_dir(task_id) / 'evidence.png'
            evidence_surface = None
            if evidence_file.is_file():
                with Image.open(evidence_file) as image:
                    evidence_surface = _surface(image)
            if route == 'deep':
                front, views, refs = _references(task_id, version, original, diagnosis, engine, True, plan.redraw_prompt, operation_id,
                                                manual_cut=task.get('reflectionCutOverride'))
                scene = _generate(task_id, version, engine, front, views, refine=operation_id, diagnosis=diagnosis)
            else:
                scene = trimesh.load_scene(artifact_dir(task_id) / f"{parent['id']}.glb", process=False)
            if actions:
                scene = (refine_scene(scene, actions, diagnosis=diagnosis) if actions.keys() & {'mouth', 'cavity'}
                         else refine_scene(scene, actions))
            match_parent = parent['assessment'].get('basis') == 'geometry-vision'
            provider = provider_status()
            local_skip = route == 'fast' and provider.get('visionLocal') and not visual_review
            use_vision = provider['visionConfigured'] and not local_skip and (route == 'deep' or match_parent or visual_review)
            geometry_note = None
            if local_skip:
                geometry_note = '本地快修采用几何评分，已跳过本机视觉复评'
            elif (match_parent or visual_review) and not provider['visionConfigured']:
                geometry_note = '当前视觉服务未配置，本版采用几何评分'
            assessed = _critique(task_id, version, scene, evidence_surface, diagnosis, engine, original_image, operation_id,
                                 use_vision=use_vision, geometry_note=geometry_note)
            record = _publish_version(task_id, version, parent['id'], route, scene, assessed, refs, started, operation_id, instruction)
            _publish_current(task_id, record, assessed, task, diagnosis, (time.monotonic()-started)*1000, operation_id)
    except TaskInactive:
        pass
    except Exception as exc:
        _fail(task_id, exc, refine=operation_id)


def _fail(task_id, exc, refine=False):
    if not isinstance(exc, (ProviderError, ValueError)):
        logger.exception('Porcelain-Agent3D task %s failed', task_id)
    message = str(exc)[:240] if isinstance(exc, (ProviderError, ValueError)) else '重建处理失败，请查看服务日志'
    try:
        if refine:
            _change(task_id, refine, refinement={'status': 'error', 'stage': '精修失败', 'error': message})
        else:
            _change(task_id, status='error', stage='失败', error=message)
    except TaskInactive:
        pass
