"""Run the Porcelain-Agent3D ablation groups through the authenticated API."""
import argparse
import csv
import os
import re
import statistics
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import trimesh
from PIL import Image, ImageDraw, ImageOps

from app.render_critic import _render

GROUPS = ('offline', 'triposr', 'hunyuan', 'cloud-direct', 'agentic')
FIELDS = ('sample', 'name', 'group', 'engine', 'status', 'taskId', 'versions',
          'geometryScore', 'visualScore', 'jointScore', 'silhouetteIoU', 'depthRatio',
          'elapsedSeconds', 'render', 'renderError', 'error')


def _model_bytes(client, url):
    path = urlsplit(url)
    if path.scheme or path.netloc or not path.path.startswith('/files/'):
        raise ValueError('模型文件地址不在当前服务内')
    return client.get(client.base_url.copy_with(path=path.path, query=path.query.encode())).raise_for_status().content


def _save_render(client, model, target):
    version = next((item for item in model.get('versions', []) if item['id'] == model.get('currentVersion')), None)
    if version and version.get('renderUrl'):
        image = Image.open(BytesIO(_model_bytes(client, version['renderUrl'])))
    else:
        scene = trimesh.load(BytesIO(_model_bytes(client, model['modelUrl'])), file_type='glb', force='scene')
        parts = [part for part in scene.dump() if isinstance(part, trimesh.Trimesh) and len(part.faces)]
        if not parts:
            raise ValueError('模型没有可渲染的网格')
        image = _render(parts, scene.bounds)
    image.save(target)


def _save_comparison(renders, groups, folder):
    width, height = 320, 370
    for sample, paths in renders.items():
        image = Image.new('RGB', (width * len(groups), height), '#f8f5ed')
        draw = ImageDraw.Draw(image)
        for index, group in enumerate(groups):
            left = index * width
            draw.text((left + 12, 12), group, fill='#162f33')
            if group in paths:
                with Image.open(paths[group]) as render:
                    tile = ImageOps.contain(render.convert('RGB'), (width - 18, height - 42))
                    image.paste(tile, (left + (width - tile.width) // 2, 30))
            else:
                draw.text((left + 12, 46), 'No verified render', fill='#4b6262')
        image.save(folder / f'{sample}-comparison.png')


def run_case(client, photo, group, cloud_engine, timeout, *, shape_prior='auto', render_path=None):
    endpoint, engine = {
        'offline': ('/reconstruct/agentic', 'silhouette'),
        'triposr': ('/reconstruct', 'triposr'),
        'hunyuan': ('/reconstruct', 'hunyuan'),
        'cloud-direct': ('/reconstruct', cloud_engine),
        'agentic': ('/reconstruct/agentic', cloud_engine),
    }[group]
    started = time.monotonic()
    data = {'engine': engine}
    if endpoint.endswith('/agentic'):
        data['shapePrior'] = shape_prior
    response = client.post(endpoint, data=data,
                           files={'file': (photo.name, photo.read_bytes(), 'image/jpeg')})
    if not response.is_success:
        raise RuntimeError(f'HTTP {response.status_code}: {response.json().get("detail", "")}')
    task_id = response.json()['taskId']
    while time.monotonic() - started < timeout:
        status = client.get(f'/task/{task_id}').raise_for_status().json()
        if status['status'] == 'success':
            break
        if status['status'] != 'processing':
            raise RuntimeError(f'{task_id}: {status.get("error") or status["status"]}')
        time.sleep(1)
    else:
        raise RuntimeError(f'{task_id}: 等待任务超时')
    model = client.get(f'/model/{task_id}').raise_for_status().json()
    quality = model['quality']
    assessment = model.get('assessment', {})
    result = dict(
        status='success', engine=model.get('resolvedEngine', engine), taskId=task_id,
        versions=len(model.get('versions', [])) or 1,
        geometryScore=quality['score'], visualScore=assessment.get('visualScore'),
        jointScore=assessment.get('score') if assessment.get('visualScore') is not None else None,
        silhouetteIoU=quality['items']['silhouette']['detail'].get('iou'),
        depthRatio=assessment.get('measurements', {}).get('depthRatio'),
        elapsedSeconds=round(time.monotonic() - started, 2),
    )
    if render_path is not None:
        try:
            _save_render(client, model, render_path)
            result['render'] = render_path.name
        except (httpx.HTTPError, TypeError, ValueError, OSError, KeyError) as exc:
            result['renderError'] = str(exc)[:300]
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=root / 'benchmark' / 'benchmark' / 'simple-v1' / 'manifest.csv')
    parser.add_argument('--api-root', default='http://127.0.0.1:8000/api')
    parser.add_argument('--groups', default='offline', help='逗号分隔，可选 ' + ','.join(GROUPS))
    parser.add_argument('--cloud-engine', choices=('hunyuan_cloud', 'tripo_cloud'), default='hunyuan_cloud')
    parser.add_argument('--timeout', type=int, default=2400)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--render-dir', type=Path, help='同时保存各组的四视图与按样本拼图')
    args = parser.parse_args()
    groups = [part.strip() for part in args.groups.split(',')]
    if any(group not in GROUPS for group in groups):
        parser.error('--groups 包含未知实验组')
    token = os.getenv('QJQN_BENCH_TOKEN')
    user = os.getenv('QJQN_BENCH_USER')
    password = os.getenv('QJQN_BENCH_PASSWORD')
    if not token and not (user and password):
        parser.error('请设置 QJQN_BENCH_TOKEN，或同时设置 QJQN_BENCH_USER 和 QJQN_BENCH_PASSWORD')
    with args.manifest.open(encoding='utf-8-sig', newline='') as manifest:
        reader = csv.DictReader(manifest)
        if not {'sample_id', 'input_file'}.issubset(reader.fieldnames or []):
            parser.error('样本清单需要 sample_id 和 input_file 列')
        samples = list(reader)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    renders = {}
    if args.render_dir:
        args.render_dir.mkdir(parents=True, exist_ok=True)
        sample_ids = [sample['sample_id'] for sample in samples]
        if len(set(sample_ids)) != len(sample_ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', value) for value in sample_ids):
            parser.error('保存渲染的 sample_id 必须唯一，且只包含英数字、下划线或连字符')
    headers = {'Authorization': f'Bearer {token}'} if token else {}
    failed = False
    with httpx.Client(base_url=args.api_root, headers=headers, timeout=45) as client, \
         args.output.open('w', encoding='utf-8-sig', newline='') as file:
        if not token:
            client.post('/auth/login', json={'username': user, 'password': password}).raise_for_status()
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for group in groups:
            scores = []
            for sample in samples:
                row = {'sample': sample['sample_id'], 'name': sample.get('display_name') or sample['sample_id'], 'group': group}
                render_path = args.render_dir / f"{sample['sample_id']}-{group}.png" if args.render_dir else None
                try:
                    row.update(run_case(
                        client, args.manifest.parent / sample['input_file'], group, args.cloud_engine, args.timeout,
                        shape_prior=sample.get('shape_prior') or 'auto', render_path=render_path,
                    ))
                    scores.append(row['geometryScore'])
                    if row.get('render'):
                        renders.setdefault(row['sample'], {})[group] = render_path
                    if row.get('renderError'):
                        failed = True
                except (httpx.HTTPError, RuntimeError, OSError, KeyError, ValueError) as exc:
                    failed = True
                    row.update(status='error', error=str(exc)[:300])
                writer.writerow(row)
                file.flush()
                print(row['sample'], group, row['status'], row.get('geometryScore', row.get('error')), flush=True)
            if scores:
                print(f'{group}: {len(scores)}/{len(samples)} · 五项分均值 {statistics.mean(scores):.1f}', flush=True)
    if args.render_dir:
        _save_comparison(renders, groups, args.render_dir)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
