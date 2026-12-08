"""Fetch only 2mv shape, 2.1 Paint, and its auxiliary weights. Never downloads 2.1 shape."""
import os
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

root = Path(os.environ.get("QJQN_DGX_ROOT", Path.home() / "porcelain-agent3d")) / "weights"
root.mkdir(parents=True, exist_ok=True)
for repo, revision, dest, patterns in (
    ("tencent/Hunyuan3D-2mv", "3a761b539b29fe4ff64714813aa9560fd66f5de0", "mv",
     ["hunyuan3d-dit-v2-mv/config.yaml","hunyuan3d-dit-v2-mv/model.fp16.safetensors"]),
    ("tencent/Hunyuan3D-2.1", "0b94677654c57bb9a6b6845cd7b704ccf551d327", "paint",
     ["hunyuan3d-paintpbr-v2-1/*"]),
    ("facebook/dinov2-giant", "611a9d42f2335e0f921f1e313ad3c1b7178d206d", "dino", ["config.json","preprocessor_config.json","model.safetensors"])
):
    snapshot_download(repo, revision=revision, local_dir=root/dest, allow_patterns=patterns)
target = root / "RealESRGAN_x4plus.pth"
if not target.is_file():
    tmp = target.with_suffix(".partial")
    urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", tmp)
    tmp.replace(target)
