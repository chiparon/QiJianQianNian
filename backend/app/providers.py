"""服务端文本与视觉模型接入。"""
import base64
import json
import os
from pathlib import Path
from urllib import error, request
from urllib.parse import urlsplit


def load_environment():
    if os.getenv('QJQN_OFFLINE_DEMO') == '1':
        for name in (
            'TOKENHUB_API_KEY', 'TENCENTCLOUD_SECRET_ID', 'TENCENTCLOUD_SECRET_KEY',
            'TRIPO_API_KEY', 'GEMINI_API_KEY', 'ATRIA_API_KEY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN',
        ):
            os.environ.pop(name, None)
        return
    path = Path(__file__).resolve().parents[1] / '.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                name, value = line.split('=', 1)
                os.environ.setdefault(name.strip(), value.strip().strip('\"\''))


load_environment()


class ProviderError(RuntimeError):
    pass


class ProviderNotConfigured(ProviderError):
    pass


class ProviderHTTPError(ProviderError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise error.HTTPError(req.full_url, code, '接口发生重定向', headers, fp)


def post_json(url, body, headers, secret, timeout=180):
    if not secret:
        raise ProviderNotConfigured('模型服务尚未配置密钥')
    req = request.Request(
        url, data=json.dumps(body, ensure_ascii=False).encode('utf-8'), method='POST',
        headers={'Content-Type': 'application/json', 'Accept': 'application/json',
                 'User-Agent': 'QiJianQianNian/1.0', **headers},
    )
    try:
        with request.build_opener(NoRedirect).open(req, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        with exc:
            if exc.code == 405:
                raise ProviderHTTPError(exc.code, '模型服务返回 405。请核对模型服务的 API 地址。') from None
            message = ''
            content_type = exc.headers.get_content_type() if exc.headers else ''
            if content_type == 'application/json' or content_type.endswith('+json'):
                message = exc.read(4096).decode('utf-8', errors='replace').replace(secret, '[redacted]')
        detail = f'：{message[:240]}' if message else ''
        raise ProviderHTTPError(exc.code, f'模型服务返回 {exc.code}{detail}') from None
    except (error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(f'模型服务连接失败：{str(exc).replace(secret, "[redacted]")[:200]}') from None
    except (ValueError, KeyError, IndexError):
        raise ProviderError('模型服务返回格式无法解析') from None


def parse_object(text):
    text = text.strip()
    if text.startswith('```'):
        text = '\n'.join(text.splitlines()[1:])
        if text.rstrip().endswith('```'):
            text = text.rstrip()[:-3]
    try:
        result = json.loads(text)
    except ValueError:
        raise ProviderError('视觉服务未返回有效 JSON') from None
    if not isinstance(result, dict):
        raise ProviderError('视觉服务返回值必须为对象')
    return result


def _local_chat_config():
    if os.getenv('QJQN_OFFLINE_DEMO') != '1':
        return None
    url = os.getenv('QJQN_LOCAL_VISION_URL', '')
    model = os.getenv('QJQN_LOCAL_VISION_MODEL', '').strip()
    parsed = urlsplit(url)
    if (model and parsed.scheme == 'http' and parsed.hostname == '127.0.0.1' and parsed.path.rstrip('/') == '/v1'
            and not (parsed.username or parsed.password or parsed.query or parsed.fragment)):
        return url.rstrip('/'), model
    return None


def _chat_completion(messages, max_tokens, empty_response_error):
    local = _local_chat_config()
    if os.getenv('QJQN_OFFLINE_DEMO') == '1' and local is None:
        raise ProviderNotConfigured('本地视觉服务未配置')
    base, model = local or (os.environ.get('ATRIA_BASE_URL', 'https://api.atria-asi.ai/v1').rstrip('/'),
                            os.environ.get('ATRIA_MODEL', 'Atria-Dawn-Preview'))
    key = 'local-only' if local else os.environ.get('ATRIA_API_KEY', '')
    body = {
        'model': model,
        'messages': messages, 'max_completion_tokens': max_tokens,
    }
    reasoning_effort = os.environ.get('ATRIA_REASONING_EFFORT', '').strip()
    if reasoning_effort:
        body['reasoning_effort'] = reasoning_effort
    try:
        timeout = int(os.environ.get('ATRIA_TIMEOUT_SECONDS', '180'))
        if timeout <= 0:
            raise ValueError()
    except ValueError:
        raise ProviderError('ATRIA_TIMEOUT_SECONDS 必须是正整数') from None
    result = post_json(f'{base}/chat/completions', body, {'Authorization': f'Bearer {key}'}, key, timeout=timeout)
    try:
        content = result['choices'][0]['message']['content']
        if not isinstance(content, str) or not content.strip():
            raise ValueError()
        return content.strip()
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProviderError(empty_response_error) from None


def text_completion(messages, max_tokens=1600):
    return _chat_completion(messages, max_tokens, '文本服务没有返回回答正文')


def _uses_chat_vision():
    return os.environ.get('QJQN_VISION_PROVIDER', 'gemini').strip().lower() == 'chat-completions'


def vision_completion(image_bytes, mime_type, prompt):
    encoded_image = base64.b64encode(image_bytes).decode('ascii')
    if _local_chat_config() or _uses_chat_vision():
        content = [
            {'type': 'text', 'text': prompt + '\n仅返回 JSON 对象。'},
            {'type': 'image_url', 'image_url': {'url': f'data:{mime_type};base64,{encoded_image}'}},
        ]
        response = _chat_completion(
            [{'role': 'user', 'content': content}], 2048, '视觉服务没有返回识别正文',
        )
        return parse_object(response)

    key = os.environ.get('GEMINI_API_KEY', '')
    base = os.environ.get('GOOGLE_GEMINI_BASE_URL', 'https://generativelanguage.googleapis.com').rstrip('/')
    model = os.environ.get('GEMINI_MODEL', 'gemini-3.8-flash')
    result = post_json(f'{base}/v1beta/models/{model}:generateContent', {
        'contents': [{'role': 'user', 'parts': [{'text': prompt}, {
            'inlineData': {'mimeType': mime_type, 'data': encoded_image},
        }]}], 'generationConfig': {'maxOutputTokens': 2048, 'responseMimeType': 'application/json'},
    }, {'x-goog-api-key': key}, key)
    try:
        parts = result['candidates'][0]['content']['parts']
        content = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
        return parse_object(content)
    except (KeyError, IndexError, TypeError):
        raise ProviderError('视觉服务没有返回识别正文') from None


def provider_status():
    if os.getenv('QJQN_OFFLINE_DEMO') == '1':
        local = _local_chat_config()
        return {'textConfigured': bool(local), 'visionConfigured': bool(local),
                'visionLocal': bool(local),
                'textModel': local[1] if local else None, 'visionModel': local[1] if local else None}
    text_configured = bool(os.environ.get('ATRIA_API_KEY'))
    text_model = os.environ.get('ATRIA_MODEL', 'Atria-Dawn-Preview')
    chat_vision = _uses_chat_vision()
    vision_base = os.environ.get('ATRIA_BASE_URL' if chat_vision else 'GOOGLE_GEMINI_BASE_URL', '')
    return {
        'textConfigured': text_configured,
        'visionConfigured': text_configured if chat_vision else bool(os.environ.get('GEMINI_API_KEY')),
        'visionLocal': urlsplit(vision_base).hostname in {'localhost', '127.0.0.1', '::1'},
        'textModel': text_model,
        'visionModel': text_model if chat_vision else os.environ.get('GEMINI_MODEL', 'gemini-3.8-flash'),
    }
