"""Isolated shape and paint processes so their CUDA allocations never overlap."""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("QJQN_DGX_ROOT", Path.home() / "porcelain-agent3d")).resolve()


def shape(job):
    import torch
    from PIL import Image
    sys.path.insert(0, str(ROOT / "src/shape"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    views = {k: Image.open(job / (k + ".png")).convert("RGBA") for k in ("front","right","back","left")
             if (job / (k + ".png")).exists()}
    if "front" not in views or len(views) < 2:
        raise ValueError("Expected front and at least one other view")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str(ROOT / "weights/mv"), subfolder="hunyuan3d-dit-v2-mv", variant="fp16")
    mesh = pipe(image=views, num_inference_steps=50, octree_resolution=380, num_chunks=20000,
                generator=torch.manual_seed(12345), output_type="trimesh")[0]
    mesh.export(job / "shape.glb")
    print("views", list(views), "mesh", len(mesh.faces), "watertight", mesh.is_watertight, flush=True)


def paint(job):
    import setuptools  # supplies distutils to BasicSR on Python 3.12
    import trimesh
    from PIL import Image
    source = ROOT / "src/paint"
    os.chdir(source)
    sys.path[:0] = [str(source), str(source / "hy3dpaint")]
    from torchvision_fix import apply_fix
    apply_fix()
    from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
    conf = Hunyuan3DPaintConfig(6, 512)
    conf.dino_ckpt_path = str(ROOT / "weights/dino")
    conf.multiview_pretrained_path = str(ROOT / "weights/paint")
    conf.realesrgan_ckpt_path = str(ROOT / "weights/RealESRGAN_x4plus.pth")
    pipe = Hunyuan3DPaintPipeline(conf)
    # Reduce the untextured mesh before UV unwrapping; never decimate the PBR seams.
    geom = trimesh.load(job / "shape.glb", force="mesh", process=True)
    geom.update_faces(geom.nondegenerate_faces() & geom.unique_faces())
    geom.remove_unreferenced_vertices()
    if not geom.is_watertight:
        geom.fill_holes()
    before = len(geom.faces)
    if before > 110000:
        smaller = geom.simplify_quadric_decimation(face_count=110000)
        smaller.update_faces(smaller.nondegenerate_faces() & smaller.unique_faces())
        smaller.remove_unreferenced_vertices()
        if smaller.is_watertight or not geom.is_watertight:
            geom = smaller
    print("paint input faces", before, "->", len(geom.faces), "watertight", geom.is_watertight, flush=True)
    geom.export(job / "paint-input.obj", digits=10)
    obj = job / "paint.obj"
    pipe(mesh_path=str(job / "paint-input.obj"), use_remesh=False, image_path=str(job / "front.png"),
         output_mesh_path=str(obj), save_glb=False)
    mesh = trimesh.load(obj, force="mesh", process=False)
    color = Image.open(obj.with_suffix(".jpg")).convert("RGB")
    metallic = Image.open(job / "paint_metallic.jpg").convert("L")
    rough = Image.open(job / "paint_roughness.jpg").convert("L")
    mr = Image.merge("RGB", (Image.new("L", rough.size, 255), rough, metallic))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=color, metallicRoughnessTexture=mr,
                                             metallicFactor=1., roughnessFactor=1.)
    normal = job / "paint_normal.jpg"
    if normal.is_file():
        mat.normalTexture = Image.open(normal).convert("RGB")
    mesh.visual.material = mat
    target = job / "result.glb"
    mesh.export(target)
    from verify_glb import inspect
    report = inspect(target)
    if not report["watertight"]:
        raise ValueError(f"PBR export failed watertight check: {report}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("shape","paint"))
    ap.add_argument("job", type=Path)
    args = ap.parse_args()
    start = time.monotonic()
    import torch
    torch.cuda.reset_peak_memory_stats()
    globals()[args.stage](args.job.resolve())
    torch.cuda.synchronize()
    print("peak_cuda_allocated_gib", round(torch.cuda.max_memory_allocated() / 1024**3, 3), flush=True)
    print(args.stage, "elapsed_seconds", round(time.monotonic() - start, 2), flush=True)
