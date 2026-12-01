"""预生成馆藏器物的分部位讲解，结果写进 backend/data/explanations.json。

思路：先让视觉模型看馆藏照片，拿到器型/纹饰的可见特征，再让文本模型结合馆藏资料
按部位讲一遍。跑一次存起来，前端点部位时直接读缓存，不用每次等模型。

用法：
    python prebuild_explanations.py                 # 全量，已存在的跳过
    python prebuild_explanations.py --ids cma-94820,cma-111799
    python prebuild_explanations.py --force         # 全部重生成
    python prebuild_explanations.py --limit 2       # 只跑前两件，验证质量
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

# 单条生成偶尔会超过默认超时，这里放宽到 4 分钟，失败还会重试。
os.environ['ATRIA_TIMEOUT_SECONDS'] = '240'

from app import knowledge, storage  # noqa: E402
from app.platform_routes import inspect_image  # noqa: E402

PART_NAMES = {'mouth': '器口', 'neck': '器颈', 'body': '器身', 'foot': '器足', 'decoration': '纹饰区域'}
CACHE_PATH = BASE / 'data' / 'explanations.json'


def load_cache():
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding='utf-8'))
    return {}


def save_cache(data):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')


def vision_of(artifact):
    """对馆藏照片跑一次视觉识别，失败返回空字典（讲解会退回纯资料模式）。"""
    image = BASE / 'data' / 'images' / f'{artifact["id"]}.jpg'
    if not image.exists():
        return {}, '缺图片'
    try:
        return inspect_image(image.read_bytes()), ''
    except Exception as exc:  # noqa: BLE001
        return {}, str(exc)[:160]


def explain_part(artifact, part_id, vision):
    name = PART_NAMES.get(part_id, part_id)
    question = (f'只讲这件{artifact["name"]}的{name}：先说{name}本身的可见特征，'
                f'再引用馆藏资料里与{name}有关的记载；其他部位一句话带过，不要逐段复述整器。')
    result = knowledge.answer_question(
        question,
        artifact['id'],
        artifact.get('category'),
        context=json.dumps(vision, ensure_ascii=False) if vision else '无图像识别结果',
    )
    return {
        'formDescription': result['answer'],
        'sources': result['sources'],
        'generatedAt': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }


def main():
    parser = argparse.ArgumentParser(description='预生成馆藏分部位讲解')
    parser.add_argument('--ids', default='', help='逗号分隔的器物 id，默认全部')
    parser.add_argument('--parts', default='', help='逗号分隔的部位 id，默认该器物 parts 全上')
    parser.add_argument('--limit', type=int, default=0, help='只跑前 N 件')
    parser.add_argument('--force', action='store_true', help='已有缓存也重生成')
    args = parser.parse_args()

    wanted = {x.strip() for x in args.ids.split(',') if x.strip()}
    parts_filter = {x.strip() for x in args.parts.split(',') if x.strip()}

    cache = load_cache()
    artifacts = storage.artifacts()
    if wanted:
        artifacts = [a for a in artifacts if a['id'] in wanted]
    if args.limit:
        artifacts = artifacts[:args.limit]

    total = 0
    done = 0
    started = time.time()
    for index, artifact in enumerate(artifacts, start=1):
        part_ids = [p['id'] for p in artifact.get('parts', [])] or list(PART_NAMES)
        if parts_filter:
            part_ids = [p for p in part_ids if p in parts_filter]
        missing = [p for p in part_ids if args.force or p not in cache.get(artifact['id'], {})]
        if not missing:
            continue
        total += len(missing)
        print(f'[{index}/{len(artifacts)}] {artifact["id"]} {artifact["name"]}：识别图像…', flush=True)
        vision, warning = vision_of(artifact)
        if warning:
            print(f'    图像识别跳过：{warning}', flush=True)
        bucket = cache.setdefault(artifact['id'], {})
        bucket['vision'] = vision
        for part_id in missing:
            item = None
            for attempt in range(3):
                try:
                    item = explain_part(artifact, part_id, vision)
                    break
                except Exception as exc:  # noqa: BLE001
                    last = str(exc)[:120]
                    print(f'    {PART_NAMES.get(part_id, part_id)} 第 {attempt+1} 次失败：{last}', flush=True)
                    time.sleep(4 * (attempt + 1))
            if not item:
                print(f'    {PART_NAMES.get(part_id, part_id)} 放弃，稍后重跑会补', flush=True)
                continue
            bucket[part_id] = item
            done += 1
            save_cache(cache)
            print(f'    {PART_NAMES.get(part_id, part_id)} 完成（{done}/{total}）', flush=True)

    elapsed = time.time() - started
    print(f'\n共生成 {done} 条，用时 {elapsed/60:.1f} 分钟，写入 {CACHE_PATH}', flush=True)


if __name__ == '__main__':
    main()
