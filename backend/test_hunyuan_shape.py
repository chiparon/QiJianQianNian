# -*- coding: utf-8 -*-
"""Hunyuan3D-2mini 形状生成真实测试（8GB 显存，不编译贴图扩展）。

权重经 robust_download.py 下载到本地 HY3DGEN_MODELS 目录；
单个 DiT safetensors 已含 model/vae/conditioner 三部分权重，无需单独下 VAE；
去背景复用项目已缓存的 u2netp，不额外下载。
"""
import time
from pathlib import Path

INPUT = Path(__file__).parent / 'data' / 'images' / 'cma-111799.jpg'
OUT = Path(__file__).parent / 'outputs' / 'hunyuan_mini_shape.glb'

def main():
    import torch
    from PIL import Image
    from rembg import remove, new_session
    from app.hunyuan_engine import get_pipeline

    print("CUDA:", torch.cuda.get_device_name(0))
    print("[1/3] u2netp 去背景 ...")
    image = Image.open(INPUT).convert("RGB")
    session = new_session("u2netp")
    cut = remove(image, session=session, bgcolor=[255, 255, 255, 0])

    print("[2/3] 加载 mini 管线（首次会下载权重）...")
    t0 = time.time()
    pipeline = get_pipeline()
    print("  加载耗时 %.1fs" % (time.time() - t0))

    print("[3/3] 形状推理 ...")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    mesh = pipeline(image=cut, num_inference_steps=30, octree_resolution=256)[0]
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    print("  推理耗时 %.1fs，峰值显存 %.2f GB" % (time.time() - t0, peak))
    print("  vertices=%d faces=%d" % (len(mesh.vertices), len(mesh.faces)))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(OUT))
    print("已导出:", OUT, "%.2f MB" % (OUT.stat().st_size / 1024**2))


if __name__ == "__main__":
    main()
