"""Shared primitives for bounded cloud generation and authenticated asset retrieval."""
import os
import time
from urllib.parse import urlsplit

import httpx

from .providers import ProviderError

TOKENHUB_ENDPOINTS = {
    'https://tokenhub.tencentmaas.com', 'https://tokenhub.tencentmaas.cn',
    'https://tokenhub-intl.tencentmaas.com', 'https://tokenhub-intl.tencentmaas.cn',
}
TENCENT_STORAGE_DOMAINS = ('myqcloud.com', 'tencentcloudapi.com', 'tencentcos.cn')


def tokenhub_endpoint():
    endpoint = os.getenv('QJQN_TOKENHUB_ENDPOINT', 'https://tokenhub.tencentmaas.com').rstrip('/')
    if endpoint not in TOKENHUB_ENDPOINTS:
        raise ProviderError('TokenHub 接入点必须是腾讯云官方域名')
    return endpoint


def validate_asset_url(url, domains):
    if not isinstance(url, str):
        raise ProviderError('云端服务未返回文件下载地址')
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ''
        valid = parsed.scheme == 'https' and not parsed.username and not parsed.password and parsed.port in (None, 443)
    except ValueError:
        valid = False
    if not valid or not any(host == domain or host.endswith('.' + domain) for domain in domains):
        raise ProviderError('云端服务返回的文件域名无效')
    return url


def download_asset(client, url, domains, max_megabytes):
    validate_asset_url(url, domains)
    # Never forward an API key to the storage host, and never follow redirects.
    with client.stream('GET', url) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data) > max_megabytes * 1024 * 1024:
                raise ProviderError(f'云端文件超过 {max_megabytes} MB')
    return bytes(data)


def download_glb(client, url, domains):
    data = download_asset(client, url, domains, 150)
    if len(data) < 20 or data[:4] != b'glTF' or int.from_bytes(data[8:12], 'little') != len(data):
        raise ProviderError('3D 服务返回的文件不是完整的 GLB')
    return data


def wait_for_job(query, progress, *, pending, success):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        progress('等待云端 3D 模型', 50)
        status, result = query()
        if status == success:
            return result
        if status not in pending:
            raise ProviderError(f'云端 3D 任务结束（{status[:40]}）')
        time.sleep(4)
    raise ProviderError('等待云端 3D 任务超时')


def request_error(provider, exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return ProviderError(f'{provider} 请求失败（HTTP {exc.response.status_code}）')
    if isinstance(exc, httpx.HTTPError):
        return ProviderError(f'{provider} 连接失败')
    return ProviderError(f'{provider} 返回格式无效')
