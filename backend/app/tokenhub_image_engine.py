"""TokenHub Hy-Image reference editing with ephemeral Tencent storage URLs."""
import base64
import json
import os

import httpx

from .cloud_3d import TENCENT_STORAGE_DOMAINS, download_asset, request_error, tokenhub_endpoint, validate_asset_url
from .providers import ProviderError

MODEL = 'hy-image-v3.5-preview'


def is_available():
    return bool(os.getenv('TOKENHUB_API_KEY') and os.getenv('QJQN_TOKENHUB_IMAGE_MODEL') == MODEL)


def _image_url(response):
    # Tencent returns the generated image in the last delta. Ignore any reasoning chunks.
    if response.headers.get('content-type', '').split(';')[0] == 'application/json':
        encoded = response.read()
        packets = (json.loads(encoded),)
    else:
        packets = (
            json.loads(line.removeprefix('data:').strip())
            for line in response.iter_lines()
            if line.startswith(('data: {', 'data:{', '{'))
        )
    for packet in packets:
        if packet.get('error'):
            raise ProviderError('TokenHub 图像生成服务拒绝本次请求')
        for option in packet.get('choices') or []:
            delta = option.get('delta') or {}
            if delta.get('type') == 'image':
                return validate_asset_url(delta['image']['url'], TENCENT_STORAGE_DOMAINS)
    raise ProviderError('TokenHub 图像生成服务未返回图片')


def edit(prompt, images):
    if not is_available():
        raise ProviderError('TokenHub 图像编辑模型尚未配置')
    key = os.environ['TOKENHUB_API_KEY']
    endpoint = tokenhub_endpoint()
    content = [{'type': 'text', 'text': prompt}]
    content.extend({
        'type': 'image_url',
        'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii')},
    } for data in images)
    try:
        with httpx.Client(timeout=110) as client:
            with client.stream(
                'POST', f'{endpoint}/v1/wand/hunyuan-image/v35-generation',
                headers={'Authorization': f'Bearer {key}'},
                json={'model': MODEL, 'size': '1024x1024',
                      'messages': [{'role': 'user', 'content': content}]},
            ) as response:
                response.raise_for_status()
                url = _image_url(response)
            return download_asset(client, url, TENCENT_STORAGE_DOMAINS, 8), url
    except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError, AttributeError) as exc:
        raise request_error('TokenHub 图像编辑', exc) from None
