"""Meshroom 多视角三维重建引擎（本地摄影测量，离线，无需账号）。

通过 subprocess 调用 Meshroom 便携版的 meshroom_batch.exe，对同一物体的
一组环绕照片执行完整 SfM + MVS 管线。8GB 显存下使用 2048 贴图、downscale=4
（8K/4K 会内存不足，这是在本机实测可行的配置）。

输出带贴图 OBJ，再用 trimesh 加载为可操作网格。只做真实本地计算，不伪造结果。
"""
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

from . import config

_lock = threading.Lock()
TEXTURE_SIDE = os.environ.get("MESHROOM_TEXTURE_SIDE", "2048")
DOWNSCALE = os.environ.get("MESHROOM_DOWNSCALE", "4")


def is_available():
    return Path(config.MESHROOM_BATCH).is_file()


def model_status():
    return {
        "status": "ready" if is_available() else "missing",
        "stage": "本地 Meshroom，按需调用",
        "error": None if is_available() else "未找到 meshroom_batch.exe，请先下载便携版",
        "executable": config.MESHROOM_BATCH,
    }


def start_preload():
    """本地管线无常驻模型，保持与其他引擎一致的接口。"""
    return None


def _find_textured_obj(output_dir):
    candidates = sorted(
        Path(output_dir).rglob("*.obj"),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("Meshroom 运行结束但未找到输出 OBJ")
    return candidates[0]


def _prepare_masked_pipeline(work, input_dir):
    from PIL import Image

    from .foreground import remove_background

    masks = work / "masks"
    masks.mkdir(exist_ok=True)
    for index, image_path in enumerate(sorted(input_dir.iterdir()), start=1):
        with Image.open(image_path) as image:
            alpha = remove_background(image).getchannel("A")
        mask = alpha.point(lambda value: 255 if value >= 128 else 0)
        if mask.getextrema() != (0, 255):
            raise RuntimeError(f"第 {index} 张照片无法分离器物，请换一张主体清楚的照片。")
        mask.save(masks / f"{image_path.stem}.png")

    template = Path(config.MESHROOM_DIR, "lib", "meshroom", "pipelines", "photogrammetry.mg")
    pipeline = json.loads(template.read_text(encoding="utf-8"))
    # Keep the original images for feature matching so the support can still aid calibration.
    pipeline["graph"]["PrepareDenseScene_1"]["inputs"]["masksFolders"] = [str(masks)]
    path = work / "masked-photogrammetry.mg"
    path.write_text(json.dumps(pipeline), encoding="utf-8")
    return path


def _camera_up(cache_dir):
    import numpy as np

    cameras_file = max(
        cache_dir.glob("StructureFromMotion/*/cameras.sfm"),
        default=None,
        key=lambda path: path.stat().st_mtime_ns,
    )
    if cameras_file is None:
        return None
    cameras = json.loads(cameras_file.read_text(encoding="utf-8"))
    poses = [entry["pose"]["transform"] for entry in cameras.get("poses", [])]
    if not poses:
        return None
    # AliceVision stores world-to-camera rotations column first. Image Y points down.
    rotations = [
        np.asarray(pose["rotation"], dtype=float).reshape(3, 3, order="F")
        for pose in poses
    ]
    image_up = -np.mean(rotations, axis=0)[1]
    length = np.linalg.norm(image_up)
    if length <= 1e-6:
        return None
    image_up /= length
    if len(poses) >= 4:
        centers = np.asarray([pose["center"] for pose in poses], dtype=float)
        _, spread, axes = np.linalg.svd(centers - centers.mean(axis=0), full_matrices=False)
        orbit_normal = axes[-1]
        agreement = float(orbit_normal @ image_up)
        # Use the orbit plane only when the camera positions span a largely planar ring.
        if spread[1] >= 0.35 * spread[0] and spread[2] < 0.25 * spread[1] and abs(agreement) > 0.85:
            image_up = np.sign(agreement) * orbit_normal
    # AliceVision's OBJ export rotates the SfM coordinate system 180 degrees about X.
    return (image_up * [1, -1, -1]).tolist()


def reconstruct(
    image_paths,
    progress=lambda stage, value: None,
    workdir=None,
    export_glb=None,
):
    """输入同一物体的多张照片路径，执行重建并返回 trimesh 网格（含贴图）。

    export_glb 给定时，会把完整带贴图场景另存为单文件 GLB。
    注意：aliceVision 无法处理含非 ASCII（如中文）的工作路径，workdir 必须
    是纯英文路径；默认使用系统临时目录（纯英文），无需手动指定。
    """
    if not is_available():
        raise RuntimeError(
            "Meshroom 便携版未就绪：请先下载并解压到 " + config.MESHROOM_DIR
        )
    if len(image_paths) < 2:
        raise RuntimeError("Meshroom 多视角重建至少需要 2 张照片")

    import tempfile

    with _lock:
        if workdir is None:
            # 系统临时目录默认是纯英文路径，规避 aliceVision 中文路径缺陷。
            temp_ctx = tempfile.TemporaryDirectory(prefix="meshroom_")
            workdir = temp_ctx.name
        else:
            temp_ctx = None
        if not workdir.isascii():
            raise RuntimeError(
                "Meshroom 工作目录含非 ASCII 字符（aliceVision 不支持中文路径），"
                "请改用纯英文路径，或不指定 workdir 以使用系统临时目录。"
            )
        try:
            work = Path(workdir)
            input_dir = work / "inputs"
            output_dir = work / "output"
            cache_dir = work / "cache"
            for d in (input_dir, output_dir, cache_dir):
                d.mkdir(parents=True, exist_ok=True)

            # 复制到统一输入目录，避免原路径含特殊字符或空格带来的问题。
            for index, src in enumerate(image_paths):
                src_path = Path(src)
                ext = src_path.suffix.lower() or ".jpg"
                shutil.copy2(
                    src_path, input_dir / f"img_{index:03d}{ext}"
                )

            progress("分离器物与背景", 16)
            pipeline = _prepare_masked_pipeline(work, input_dir)
            progress("SfM 特征提取与相机配准", 20)
            command = [
                config.MESHROOM_BATCH,
                "--pipeline", str(pipeline),
                "--input", str(input_dir),
                "--output", str(output_dir),
                "--cache", str(cache_dir),
                "--paramOverrides",
                f"Texturing_1.textureSide={TEXTURE_SIDE}",
                f"Texturing_1.downscale={DOWNSCALE}",
                "Texturing_1.colorMapping.colorMappingFileType=png",
            ]
            sensor_db = Path(
                config.MESHROOM_DIR, "aliceVision", "share", "aliceVision",
                "cameraSensors.db",
            )
            if sensor_db.is_file():
                command.extend(
                    [f"CameraInit_1.sensorDatabase={sensor_db}"]
                )

            # 中文 Windows 下 meshroom 输出为本地编码（GBK），用字节模式读取
            # 再容错解码，避免 UTF-8 解码线程崩溃。
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=int(os.environ.get("MESHROOM_TIMEOUT", "1800")),
            )
            if result.returncode != 0:
                stdout = result.stdout.decode("utf-8", errors="replace")
                stderr = result.stderr.decode("utf-8", errors="replace")
                tail = stdout[-800:] + stderr[-800:]
                raise RuntimeError(
                    f"meshroom_batch 退出码 {result.returncode}：{tail}"
                )

            progress("MVS 稠密重建与纹理生成", 80)
            obj_path = _find_textured_obj(output_dir)

            import trimesh

            loaded = trimesh.load(obj_path, force="scene")
            if export_glb is not None:
                if not str(export_glb).isascii():
                    raise RuntimeError("GLB 导出路径含非 ASCII 字符，请改用纯英文路径")
                loaded.export(str(export_glb))
            if isinstance(loaded, trimesh.Scene):
                mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else trimesh.util.concatenate(
                    tuple(loaded.geometry.values())
                )
            else:
                mesh = loaded
            progress("重建完成", 98)
            mesh.metadata["source_obj"] = str(obj_path)
            mesh.metadata["camera_up"] = _camera_up(cache_dir)
            if export_glb is not None:
                mesh.metadata["exported_glb"] = str(export_glb)
            return mesh
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()
