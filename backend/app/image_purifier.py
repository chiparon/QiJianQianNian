"""Agent 2: prepare the front evidence and optional AI-generated reference views."""
import base64
import io
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, grey_opening, label

from . import tokenhub_image_engine
from .foreground import model_cache_dir, remove_background
from .providers import ProviderError, ProviderHTTPError, post_json

ANGLES = {'right': '右侧 90°', 'back': '背面 180°', 'left': '左侧 90°'}


def image_edit_configured():
    return tokenhub_image_engine.is_available() or bool(os.getenv('QJQN_GEMINI_IMAGE_MODEL') and os.getenv('GEMINI_API_KEY'))


def encode_image(image, format='JPEG'):
    output = io.BytesIO()
    image.save(output, format=format, **({'quality': 92, 'subsampling': 0} if format == 'JPEG' else {}))
    return output.getvalue()


def _decode(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError('参考图像素过大')
        result = ImageOps.exif_transpose(image).convert('RGB')
    result.thumbnail((960, 960))
    return result


def _edit(prompt, *images):
    if tokenhub_image_engine.is_available():
        image_bytes, hosted_url = tokenhub_image_engine.edit(prompt, images)
        try:
            return _decode(image_bytes), hosted_url
        except (ValueError, OSError):
            raise ProviderError('TokenHub 图像编辑服务没有返回可读取的参考图') from None
    key = os.getenv('GEMINI_API_KEY', '')
    model = os.getenv('QJQN_GEMINI_IMAGE_MODEL', '')
    base = os.getenv('GOOGLE_GEMINI_IMAGE_BASE_URL') or os.getenv('GOOGLE_GEMINI_BASE_URL', 'https://generativelanguage.googleapis.com')
    parts = [{'text': prompt}]
    parts.extend({'inlineData': {'mimeType': 'image/jpeg',
                                 'data': base64.b64encode(image).decode('ascii')}} for image in images)
    url = f"{base.rstrip('/')}/v1beta/models/{model}:generateContent"
    body = {'contents': [{'parts': parts}], 'generationConfig': {'responseModalities': ['TEXT', 'IMAGE']}}
    try:
        response = post_json(url, body, {'x-goog-api-key': key}, key, timeout=90)
    except ProviderHTTPError as exc:
        message = str(exc).lower()
        if exc.status_code not in {400, 422} or not any(word in message for word in ('modalit', '模态')):
            raise
        # Retry only an explicit pre-generation modality rejection.
        response = post_json(url, {**body, 'generationConfig': {'responseModalities': ['IMAGE']}},
                             {'x-goog-api-key': key}, key, timeout=90)
    try:
        for part in response['candidates'][0]['content']['parts']:
            data = part.get('inlineData') or part.get('inline_data')
            if data and not part.get('thought'):
                return _decode(base64.b64decode(data['data'], validate=True)), None
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        pass
    raise ProviderError('图像编辑服务没有返回有效参考图')


@lru_cache(maxsize=1)
def _birefnet(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])


def _grabcut(image):
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    x = max(1, int(width * .025))
    y = max(1, int(height * .025))
    mask = np.zeros((height, width), np.uint8)
    result = cv2.grabCut(rgb, mask, (x, y, width - 2*x, height - 2*y),
                         np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_RECT)[0]
    return (result == cv2.GC_FGD) | (result == cv2.GC_PR_FGD)


def _birefnet_mask(logits):
    # The ONNX output is a logit. Add only a local, supported border around
    # confident pixels and close tiny gaps without filling enclosed ear holes.
    core = (logits >= .20).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    near = cv2.dilate(core, kernel) > 0
    mask = (core > 0) | (near & (logits >= -.55))
    background, _ = label(~mask)
    exterior = np.unique(np.r_[background[0], background[-1], background[:, 0], background[:, -1]])
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    return mask | (closed & np.isin(background, exterior) & (logits > -1.1))


def _segment(image):
    warnings = []
    cache = model_cache_dir()
    bundled = cache / 'BiRefNet-general-epoch_244.onnx'
    path = os.getenv('QJQN_BIREFNET_ONNX') or (str(bundled) if bundled.is_file() else None)
    if path:
        try:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            session = _birefnet(path)
            pixels = np.asarray(image.resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255
            normalized = (pixels - (.485, .456, .406)) / (.229, .224, .225)
            tensor = normalized.transpose(2, 0, 1)[None].astype(np.float32)
            pred = session.run(None, {session.get_inputs()[0].name: tensor})[0][0, 0]
            alpha = cv2.resize(pred, image.size, interpolation=cv2.INTER_LINEAR)
            mask = _birefnet_mask(alpha)
            if mask.any():
                return mask, 'BiRefNet', warnings
            warnings.append('BiRefNet 未识别到前景')
        except Exception:
            # Optional weights can fail to load even when ONNXRuntime itself is available.
            warnings.append('BiRefNet 权重或推理不可用')
    if (cache / 'u2netp.onnx').is_file():
        try:
            alpha = np.asarray(remove_background(image))[:, :, 3]
            if (alpha > 150).any():
                return alpha > 150, 'U2NetP', warnings
        except (RuntimeError, ValueError, OSError, ImportError):
            warnings.append('U2NetP 不可用')
    try:
        return _grabcut(image), 'GrabCut', warnings
    except cv2.error:
        raise ValueError('无法提取器物前景，请尝试完整入镜且背景简单的照片') from None


def detect_reflection_cut(image, mask, *, correlation_floor=.28):
    """Find the top of a dark seam between a narrow foot and its reflected texture."""
    height, width = mask.shape
    if height < 80 or not mask.any():
        return None
    widths = gaussian_filter1d(mask.sum(axis=1).astype(float), max(1, height * .0025))
    broadest = int(np.argmax(widths))
    xs = np.flatnonzero(mask[broadest])
    if len(xs) < 20:
        return None
    center = round(float(np.median(xs)))
    radius = round(widths[broadest] * .22)
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)[:, max(0, center-radius):min(width, center+radius)]
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    luminance = gaussian_filter1d(gray.mean(axis=1), max(1, height * .0015))
    gap = max(3, round(height * .008))
    reach = max(gap + 6, round(height * .046))
    offsets = np.arange(gap, reach, max(1, height // 600))
    lookback = max(4, round(height * .024))
    candidates = []
    for row in range(round(height * .62), min(height - reach, round(height * .96))):
        above_width = widths[row - lookback:row - gap].mean()
        below_width = widths[row + gap:row + reach].mean()
        if above_width < widths[broadest] * .23 or not .3 <= widths[row] / above_width <= .94:
            continue
        if not .48 <= below_width / above_width <= 1.3:
            continue
        above, below = gray[row - offsets, ::2], gray[row + offsets, ::2]
        foreground, reflection = float(above.mean()), float(below.mean())
        if foreground < 18 or not .24 <= reflection / foreground <= .93:
            continue
        seam = luminance[row] / max(1, min(foreground, reflection))
        if seam > .68:
            continue
        a, b = above - foreground, below - reflection
        correlation = float(np.sum(a * b) / max(1, np.linalg.norm(a) * np.linalg.norm(b)))
        if correlation >= correlation_floor:
            candidates.append((correlation + .18 * (1 - seam), row, foreground))
    if not candidates:
        return None
    _, seam_row, foreground = max(candidates)
    # Cut at the top edge of the dark seam, before the mirrored object starts.
    row = seam_row
    while row > seam_row - gap and luminance[row - 1] < foreground * .32:
        row -= 1
    return row / height


def _has_side_notch(mask, x, y):
    """Flag a sustained inward jump in a weakly segmented body silhouette."""
    height, width = np.ptp(y) + 1, np.ptp(x) + 1
    body = slice(round(height * .36), round(height * .90))
    crop = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    for edge in (crop.argmax(axis=1), crop[:, ::-1].argmax(axis=1)):
        smooth = grey_opening(edge, size=max(7, round(height * .14)))
        notches, count = label((edge - smooth)[body] > max(4, width * .018))
        if count and np.bincount(notches)[1:].max() >= max(5, round(height * .015)):
            return True
    return False


def _foreground(image, diagnosis=None, *, manual_cut=None):
    mask, method, warnings = _segment(image)
    cut = None
    if diagnosis is not None:
        local = None
        if manual_cut is None:
            local = detect_reflection_cut(image, mask, correlation_floor=.42 if diagnosis.get('hasReflection') is False else .28)
        vision = diagnosis.get('bottomCut')
        for ratio, source in ((manual_cut, 'manual'), (local, 'auto')):
            if ratio is not None:
                cut = {'ratio': ratio, 'source': source, 'row': round(image.height * ratio), 'height': image.height}
                break
        if local is not None and vision is not None and abs(vision - local) > .035:
            warnings.append('视觉建议与像素分界不一致，已采用检测到的反射分界')
        elif manual_cut is None and local is None and vision is not None:
            warnings.append('照片中未确认视觉模型建议的倒影分界，已保留器足')
    if cut:
        clipped = mask.copy()
        clipped[cut['row']:] = False
        removed = int(mask.sum() - clipped.sum())
        if removed and clipped.sum() >= mask.sum() * .65:
            mask = clipped
            cut['removedPixels'] = removed
        else:
            if removed:
                warnings.append('候选切线将裁去过多前景，已保留原始器足')
            cut = None
    regions, count = label(mask)
    if not count:
        raise ValueError('照片中未提取到器物前景')
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    mask = regions == sizes.argmax()
    y, x = np.where(mask)
    if np.ptp(y) < 20 or np.ptp(x) < 10 or mask.mean() < .015:
        raise ValueError('器物前景太小，请上传完整入镜的照片')
    if method in {'U2NetP', 'GrabCut'} and _has_side_notch(mask, x, y):
        raise ValueError('备用分割在器身边缘留下明显缺口。已暂停出模，请启用 BiRefNet 或换用器身边缘清晰的照片。')
    rgba = image.convert('RGBA')
    rgba.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return rgba, method, warnings, cut


def _frame(foreground, size=800):
    foreground = foreground.crop(foreground.getbbox())
    margin = round(size * .08)
    available = size - 2 * margin
    scale = available / max(foreground.size)
    resized = foreground.resize(tuple(max(1, round(n * scale)) for n in foreground.size), Image.Resampling.LANCZOS)
    image = Image.new('RGB', (size, size), '#f0efeb')
    image.paste(resized, ((size-resized.width)//2, (size-resized.height)//2), resized.getchannel('A'))
    return image


def measure_paired_depth(front, side):
    """Measure the body in two silhouettes after independent height normalization."""
    def body_ratio(image):
        mask = np.asarray(image.getchannel('A')) > 128
        rows, cols = np.nonzero(mask)
        if not len(rows):
            raise ValueError('照片没有可测量的器物前景')
        top, bottom = int(rows.min()), int(rows.max())
        height = bottom - top + 1
        if height < 30 or np.ptp(cols) < 12:
            raise ValueError('器物完整入镜后才能测量厚宽比')
        body = mask[top + round(height * .28):top + round(height * .77)]
        widths = body.shape[1] - body.argmax(axis=1) - body[:, ::-1].argmax(axis=1)
        widths = widths[body.any(axis=1)]
        if len(widths) < height * .35:
            raise ValueError('器身轮廓不连续，请检查侧面照片')
        # A sustained near-maximum is less sensitive to tiny detached projections.
        return float(np.quantile(widths, .9)) / height

    front_ratio, side_ratio = body_ratio(front), body_ratio(side)
    return {'frontWidthHeight': round(front_ratio, 4), 'sideWidthHeight': round(side_ratio, 4),
            'ratio': round(float(np.clip(side_ratio / front_ratio, .22, 1.15)), 4)}


def purify(original, diagnosis, *, cloud=False, instruction=None, manual_cut=None):
    image = _decode(original)
    warnings = []
    defects = [name for key, name in (
        ('hasReflection', '桌面倒影'), ('hasWatermark', '画面水印'),
        ('hasSpecularGlare', '玻璃反光与强高光'), ('hasOcclusion', '外物遮挡'), ('hasTilt', '轻微拍摄倾斜'),
    ) if diagnosis[key]]
    can_edit = cloud and image_edit_configured()
    local_error = None
    try:
        front, method, warnings, cut = _foreground(image, diagnosis, manual_cut=manual_cut)
    except ValueError as exc:
        local_error = exc
        cut = None
    if can_edit and (defects or instruction):
        prompt = ('生成一张同一件瓷器的标准正视修复参考图，浅灰纯色背景，完整保留器足、口沿、附件开孔和原图纹饰。'
                  '移除下列干扰，禁止补画原图清楚展示的纹饰或铭文，输出一张完整器物图。'
                  f'干扰：{defects}。位置：{diagnosis["regions"]}。')
        if instruction:
            prompt += f'定向修改要求：{instruction}'
        try:
            reference = image.crop((0, 0, image.width, cut['row'])) if cut else image
            generated, _ = _edit(prompt, encode_image(reference))
            edited_front, edited_method, edited_warnings, _ = _foreground(generated)
            return edited_front, edited_method, True, warnings + edited_warnings, cut
        except ProviderError:
            if instruction:
                raise
            warnings.append('图像编辑失败，使用原照片进行本地分割')
        except ValueError:
            if instruction:
                raise
            warnings.append('编辑图无法提取器物，改用原照片前景')
    if local_error is not None:
        raise local_error
    return front, method, False, warnings, cut


def cloud_front(front):
    return encode_image(_frame(front))


def synthesize(front, diagnosis, instruction=None):
    if not image_edit_configured():
        raise ProviderError('图像编辑服务尚未配置')
    ratio = diagnosis['depthRatio']
    if ratio is None and diagnosis['flatProfile']:
        ratio = .33
    prior = f'器型：{diagnosis["type"]}。附件：{diagnosis["attachments"]}。'
    if ratio:
        prior += f'侧视厚度约为正面宽度的 {ratio:.0%}。'
    if diagnosis['axisSymmetric'] is True:
        prior += '主体参考旋转对称，按可见证据摆放附件。'
    source = cloud_front(front)
    # A shared reference keeps glaze, scale and parts consistent across generations.
    views, hosted = {}, {}
    for view, angle in ANGLES.items():
        prompt = (f'第一张是正面参考，输出同一器物的单张正投影{angle}。{prior}'
                  '同一釉色、同一器足与器口和附件数量，禁止添加新装饰和文字。'
                  '保持垂直、等尺度、器物完整居中，浅灰纯色背景，无地面倒影。')
        if views:
            prompt += '第二张是已推断的右视图，仅供结构与釉色一致性参考。'
        if instruction:
            prompt += f'定向修改要求：{instruction}'
        generated, url = _edit(prompt, source, *([views['right']] if views else []))
        views[view] = encode_image(ImageOps.pad(generated, (800, 800), color='#f0efeb'))
        if url:
            hosted[view] = url
    return views, hosted


def view_grid(front, views):
    grid = Image.new('RGB', (960, 240), '#f0efeb')
    for index, data in enumerate([cloud_front(front), *(views[key] for key in ANGLES)]):
        with Image.open(io.BytesIO(data)) as image:
            grid.paste(image.resize((240, 240), Image.Resampling.LANCZOS), (index * 240, 0))
    return grid
