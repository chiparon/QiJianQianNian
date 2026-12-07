"""Tripo global OpenAPI v3 adapter."""
import os

import httpx

from .cloud_3d import download_glb, request_error, wait_for_job
from .providers import ProviderError

API = 'https://openapi.tripo3d.ai/v3'
NAME = 'Tripo 3D'


def is_available():
    return bool(os.getenv('TRIPO_API_KEY'))


def reconstruct(image_bytes, progress, *, views=None):
    headers = {'Authorization': f"Bearer {os.environ['TRIPO_API_KEY']}"}

    def data(response):
        response.raise_for_status()
        payload = response.json()
        if payload['code'] != 0:
            raise ProviderError(f"{NAME} 返回错误码 {payload['code']}")
        return payload['data']

    try:
        with httpx.Client(timeout=40) as client:
            def upload(image):
                return data(client.post(
                    f'{API}/files', headers=headers, files={'file': ('reference.jpg', image, 'image/jpeg')},
                ))['file_token']

            progress('上传 Tripo 参考图', 20)
            front = upload(image_bytes)
            body = {'model': os.getenv('QJQN_TRIPO_CLOUD_MODEL', 'v3.1-20260211'),
                    'texture': True, 'pbr': True,
                    'face_limit': int(os.getenv('QJQN_TRIPO_FACE_LIMIT', '100000'))}
            if views:
                path = 'multiview-to-model'
                body['inputs'] = [{'front': front}, *({view: upload(image)} for view, image in views.items())]
            else:
                path = 'image-to-model'
                body['input'] = front
                body['orientation'] = 'align_image'
            job = data(client.post(f'{API}/generation/{path}', headers=headers, json=body))['task_id']

            def query():
                task = data(client.get(f'{API}/tasks/{job}', headers=headers))
                return task.get('status', 'unknown'), task.get('output')

            output = wait_for_job(query, progress, pending={'queued', 'running', 'unknown'}, success='success')
            progress('下载 Tripo PBR 模型', 75)
            return download_glb(client, output['model_url'], ('tripo3d.ai', 'tripo3d.com'))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise request_error(NAME, exc) from None
