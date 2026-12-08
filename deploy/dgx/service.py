"""Private service. Bind to 127.0.0.1 and use SSH forwarding."""
from importlib.util import find_spec
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from infer import ROOT

app = FastAPI()
gpu = threading.Lock()
worker = Path(__file__).with_name("infer.py")


@app.get("/health")
def health():
    files = ("mv/hunyuan3d-dit-v2-mv/model.fp16.safetensors", "dino/model.safetensors",
             "paint/hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin",
             "paint/hunyuan3d-paintpbr-v2-1/image_encoder/model.safetensors",
             "paint/hunyuan3d-paintpbr-v2-1/text_encoder/pytorch_model.bin",
             "paint/hunyuan3d-paintpbr-v2-1/vae/diffusion_pytorch_model.bin", "RealESRGAN_x4plus.pth")
    missing = [name for name in files if not (ROOT / "weights" / name).is_file()]
    if not find_spec("custom_rasterizer_kernel"):
        missing.append("custom_rasterizer_kernel")
    if not list((ROOT / "src/paint/hy3dpaint/DifferentiableRenderer").glob("mesh_inpaint_processor*.so")):
        missing.append("mesh_inpaint_processor")
    return {"ready": not missing, "missing": missing, "engine": "Hunyuan3D-2mv + Hunyuan3D-2.1 Paint"}


@app.post("/generate")
def generate(front: UploadFile = File(...), right: UploadFile | None = None,
             back: UploadFile | None = None, left: UploadFile | None = None):
    if not any((right, back, left)):
        raise HTTPException(422, "Supply at least two views")
    if not gpu.acquire(blocking=False):
        raise HTTPException(409, "GPU busy")
    try:
        job = ROOT / "jobs" / uuid.uuid4().hex
        job.mkdir(mode=0o700, parents=True)
        for name, upload in (("front",front),("right",right),("back",back),("left",left)):
            if upload is None:
                continue
            if upload.size and upload.size > 20 * 1024**2:
                raise HTTPException(413, "Image too large")
            try:
                with Image.open(upload.file) as im:
                    if im.width * im.height > 24_000_000:
                        raise HTTPException(413, "Image too large")
                    im.convert("RGBA").save(job / (name + ".png"))
            except (ValueError, OSError) as e:
                raise HTTPException(422, "Invalid image") from e
        with (job / "inference.log").open("w") as log:
            for stage in ("shape", "paint"):
                p = subprocess.run([sys.executable, str(worker), stage, str(job)], stdout=log, stderr=subprocess.STDOUT)
                if p.returncode:
                    raise HTTPException(500, f"{stage} failed, job {job.name}")
        from verify_glb import inspect
        import json
        report = inspect(job / "result.glb")
        (job / "result.json").write_text(json.dumps(report, indent=2))
        return FileResponse(job / "result.glb", media_type="model/gltf-binary")
    finally:
        gpu.release()
