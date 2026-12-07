"""Tencent Cloud Hy3D adapters for TokenHub and the TC3 API."""
import base64
import hashlib
import hmac
import json
import os
import re
import time
from datetime import datetime, timezone

import httpx

from .cloud_3d import TENCENT_STORAGE_DOMAINS, download_glb, request_error, tokenhub_endpoint, validate_asset_url, wait_for_job
from .providers import ProviderError

HOST = 'ai3d.tencentcloudapi.com'
NAME = '腾讯云混元 3D Pro'
TOKENHUB_NAME = '腾讯云 TokenHub 混元 3D'


def is_available():
    return bool(os.getenv('TOKENHUB_API_KEY') or (
        os.getenv('TENCENTCLOUD_SECRET_ID') and os.getenv('TENCENTCLOUD_SECRET_KEY')
    ))


def uses_hosted_views():
    return bool(os.getenv('TOKENHUB_API_KEY'))


def _tokenhub_call(client, endpoint, action, body, key):
    response = client.post(f'{endpoint}/v1/api/3d/{action}', json=body,
                           headers={'Authorization': f'Bearer {key}'})
    if response.is_error:
        detail = ''
        try:
            payload = response.json()
            candidate = payload.get('error', payload)
            code = candidate.get('code') if isinstance(candidate, dict) else None
            request_id = payload.get('request_id')
            safe = [value for value in (code, request_id)
                    if isinstance(value, str) and value != key and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', value)
                    and not value.startswith('sk-')]
            detail = f' / {", ".join(safe)}' if safe else ''
        except (ValueError, AttributeError):
            pass
        raise ProviderError(f'{TOKENHUB_NAME} 请求失败（HTTP {response.status_code}{detail}）')
    response.raise_for_status()
    return response.json()


def _tokenhub_reconstruct(image_bytes, progress, key, views):
    endpoint = tokenhub_endpoint()
    model = os.getenv('QJQN_TOKENHUB_3D_MODEL', 'hy-3d-3.1')
    if model not in {'hy-3d-3.0', 'hy-3d-3.1'}:
        raise ProviderError('TokenHub 3D 模型请选择 hy-3d-3.1 或 hy-3d-3.0')
    body = {'model': model, 'image_base64': base64.b64encode(image_bytes).decode('ascii'),
            'enable_pbr': True, 'face_count': 120000}
    if views:
        body['multi_view_images'] = [
            {'view_type': angle, 'view_image_url': validate_asset_url(url, TENCENT_STORAGE_DOMAINS)}
            for angle, url in views.items()
        ]
    try:
        with httpx.Client(timeout=45) as client:
            progress('提交 TokenHub 混元 3D 任务', 20)
            job = _tokenhub_call(client, endpoint, 'submit', body, key)['id']

            def query():
                result = _tokenhub_call(client, endpoint, 'query', {'model': model, 'id': job}, key)
                return result['status'], result

            result = wait_for_job(query, progress, pending={'queued', 'in_progress'}, success='completed')
            url = next((item['url'] for item in result['data'] if item['type'].lower() == 'glb'), None)
            progress('下载 TokenHub PBR 模型', 75)
            return download_glb(client, url, TENCENT_STORAGE_DOMAINS)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise request_error(TOKENHUB_NAME, exc) from None


def _call(client, action, body):
    secret_id = os.environ['TENCENTCLOUD_SECRET_ID']
    secret_key = os.environ['TENCENTCLOUD_SECRET_KEY']
    payload = json.dumps(body, separators=(',', ':')).encode()
    timestamp = int(time.time())
    date = datetime.fromtimestamp(timestamp, timezone.utc).strftime('%Y-%m-%d')
    content_type = 'application/json; charset=utf-8'
    signed = 'content-type;host'
    canonical = f'POST\n/\n\ncontent-type:{content_type}\nhost:{HOST}\n\n{signed}\n{hashlib.sha256(payload).hexdigest()}'
    scope = f'{date}/ai3d/tc3_request'
    algorithm = 'TC3-HMAC-SHA256'
    to_sign = f'{algorithm}\n{timestamp}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}'
    signing_key = ('TC3' + secret_key).encode()
    for value in (date, 'ai3d', 'tc3_request'):
        signing_key = hmac.digest(signing_key, value.encode(), 'sha256')
    signature = hmac.digest(signing_key, to_sign.encode(), 'sha256').hex()
    headers = {
        'Authorization': f'{algorithm} Credential={secret_id}/{scope}, SignedHeaders={signed}, Signature={signature}',
        'Content-Type': content_type, 'X-TC-Action': action,
        'X-TC-Timestamp': str(timestamp), 'X-TC-Version': '2025-05-13',
        'X-TC-Region': os.getenv('TENCENTCLOUD_AI3D_REGION', 'ap-guangzhou'),
    }
    if token := os.getenv('TENCENTCLOUD_SESSION_TOKEN'):
        headers['X-TC-Token'] = token
    response = client.post(f'https://{HOST}/', content=payload, headers=headers)
    response.raise_for_status()
    result = response.json()['Response']
    if 'Error' in result:
        raise ProviderError(f"{NAME} 返回 {result['Error'].get('Code', '未知错误')}")
    return result


def reconstruct(image_bytes, progress, *, views=None):
    if key := os.getenv('TOKENHUB_API_KEY'):
        return _tokenhub_reconstruct(image_bytes, progress, key, views)

    def encode(data):
        return base64.b64encode(data).decode('ascii')

    body = {'Model': os.getenv('QJQN_HUNYUAN_CLOUD_MODEL', '3.1'),
            'ImageBase64': encode(image_bytes), 'EnablePBR': True, 'FaceCount': 120000}
    if views:
        body['MultiViewImages'] = [
            {'ViewType': view, 'ViewImageBase64': encode(data)} for view, data in views.items()
        ]
    try:
        with httpx.Client(timeout=40) as client:
            progress('提交混元 3D Pro 任务', 20)
            job = _call(client, 'SubmitHunyuanTo3DProJob', body)['JobId']

            def query():
                result = _call(client, 'QueryHunyuanTo3DProJob', {'JobId': job})
                return result['Status'], result

            result = wait_for_job(query, progress, pending={'WAIT', 'RUN'}, success='DONE')
            url = next((item['Url'] for item in result['ResultFile3Ds'] if item['Type'].lower() == 'glb'), None)
            progress('下载混元 PBR 模型', 75)
            return download_glb(client, url, TENCENT_STORAGE_DOMAINS)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise request_error(NAME, exc) from None
