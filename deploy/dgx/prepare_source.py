"""Adapt upstream's local checkpoint resolution and optional Blender exporter for ARM."""
import os
from pathlib import Path

root = Path(os.environ.get("QJQN_DGX_ROOT", Path.home() / "porcelain-agent3d"))
paint = root / "src/paint/hy3dpaint"


def replace(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if old not in text:
        raise RuntimeError(f"Unexpected upstream layout: {path}")
    path.write_text(text.replace(old, new, 1))


replace(paint / "utils/multiview_utils.py",
        "model_path = huggingface_hub.snapshot_download(",
        "model_path = config.multiview_pretrained_path if os.path.isdir(config.multiview_pretrained_path) else huggingface_hub.snapshot_download(")
replace(paint / "DifferentiableRenderer/mesh_utils.py", "import bpy\n",
        "try:\n    import bpy\nexcept ModuleNotFoundError:\n    bpy = None  # Only used by the optional Blender export.\n")

# Nine significant decimal digits round-trip IEEE float32 POSITION values.
# Keep UV coordinates, face ordering and texture serialization unchanged.
replace(paint / "DifferentiableRenderer/mesh_utils.py",
        'fmt="v %.6f %.6f %.6f"', 'fmt="v %.9g %.9g %.9g"')
