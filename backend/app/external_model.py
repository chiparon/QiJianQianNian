"""Load a self-contained GLB and simplify geometry without discarding its UV charts."""

import json
import struct

import numpy as np
import trimesh
from PIL import Image

from .interactive_refine import normalize_scene

MAX_UPLOAD_BYTES = 160 * 1024**2
_MAX_FACES = 4_000_000
_BROWSE_LIMIT = 200_000
_SIMPLIFY_TARGET = 110_000
_TEXTURE_SLOTS = ('baseColorTexture', 'normalTexture', 'metallicRoughnessTexture', 'occlusionTexture', 'emissiveTexture')


def _validate_container(path):
    with path.open('rb') as source:
        header = source.read(20)
        if len(header) != 20:
            raise ValueError('无法读取 GLB 文件头')
        magic, version, length, json_length, kind = struct.unpack('<4s4I', header)
        if magic != b'glTF' or version != 2 or length != path.stat().st_size or kind != 0x4E4F534A:
            raise ValueError('请选择完整的 glTF 2.0 二进制模型（.glb）')
        if not 0 < json_length <= min(length - 20, 8 * 1024**2):
            raise ValueError('GLB 模型描述过大或已损坏')
        try:
            info = json.loads(source.read(json_length))
        except (ValueError, RecursionError):
            raise ValueError('GLB 模型描述无效') from None
    if not isinstance(info, dict):
        raise ValueError('GLB 模型描述无效')
    try:
        for item in [*info.get('buffers', []), *info.get('images', [])]:
            if 'uri' in item and not item['uri'].startswith('data:'):
                raise ValueError('GLB 必须内嵌所有贴图和网格数据')
        unsupported = {'KHR_draco_mesh_compression', 'EXT_meshopt_compression', 'KHR_texture_basisu'}
        if unsupported.intersection(info.get('extensionsUsed', [])):
            raise ValueError('请将压缩模型重新导出为含标准网格和 PNG/JPEG 贴图的 GLB')
        accessors = info.get('accessors', [])
        if any(item['count'] > _MAX_FACES * 3 for item in accessors):
            raise ValueError('GLB 网格数据过大')
    except (AttributeError, TypeError, KeyError):
        raise ValueError('GLB 模型描述无效') from None


def _geometry_only(parts):
    mesh = trimesh.util.concatenate([
        trimesh.Trimesh(vertices=part.vertices, faces=part.faces, process=False) for part in parts
    ])
    mesh.merge_vertices()
    return mesh


def _decimate(part, target):
    import pymeshlab as ml

    uv = getattr(part.visual, 'uv', None)
    colors = trimesh.visual.color.to_float(part.visual.vertex_colors) if part.visual.kind == 'vertex' else None
    options = {'v_tex_coords_matrix': np.asarray(uv)} if uv is not None else {}
    if colors is not None:
        options['v_color_matrix'] = colors
    worker = ml.MeshSet()
    worker.add_mesh(ml.Mesh(vertex_matrix=np.asarray(part.vertices), face_matrix=part.faces.astype(np.int32), **options))
    try:
        if uv is not None:
            worker.compute_texcoord_transfer_vertex_to_wedge()
            # MeshLab needs a texture slot to index the wedges. The real PBR maps stay in trimesh.
            worker.set_texture_per_mesh(textname='reference.png', use_dummy_texture=True, dummy_img_size=8)
            worker.meshing_remove_duplicate_vertices()
            worker.meshing_decimation_quadric_edge_collapse_with_texture(
                targetfacenum=target, extratcoordw=2., preservenormal=True)
        else:
            worker.meshing_decimation_quadric_edge_collapse(targetfacenum=target, preservenormal=True)
    except ml.PyMeshLabException as exc:
        raise ValueError('网格或纹理坐标不适合保留接缝的简化，请检查导出模型') from exc
    simplified = worker.current_mesh()
    vertices, faces = simplified.vertex_matrix(), simplified.face_matrix()
    if not len(faces):
        raise ValueError('模型简化后没有有效的三角面')
    if uv is None:
        vertex_colors = simplified.vertex_color_matrix() if colors is not None else None
        return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)

    # Export splits only at actual texture seams. Geometry and PBR maps retain separate representations.
    corners = np.column_stack([faces.ravel(), simplified.wedge_tex_coord_matrix()])
    pairs, indexed = np.unique(corners, axis=0, return_inverse=True)
    vertex_ids = pairs[:, 0].astype(np.int64)
    mesh = trimesh.Trimesh(vertices=vertices[vertex_ids], faces=indexed.reshape(-1, 3), process=False)
    mesh.vertex_normals = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals[vertex_ids]
    mesh.visual = trimesh.visual.TextureVisuals(uv=pairs[:, 1:], material=part.visual.material)
    return mesh


def optimize_browse_textures(scene):
    for part in scene.geometry.values():
        material = getattr(part.visual, 'material', None)
        for slot in _TEXTURE_SLOTS:
            image = getattr(material, slot, None)
            if image is None:
                continue
            size = 2048 if slot in {'baseColorTexture', 'emissiveTexture'} else 1024
            # Keep alpha and packed/normal channel data lossless. JPEG is used only for opaque color.
            simplify_color = slot == 'baseColorTexture' and image.mode == 'RGB' and material.alphaMode in (None, 'OPAQUE')
            if max(image.size) > size or simplify_color:
                image = image.copy()
                image.thumbnail((size, size), Image.Resampling.LANCZOS)
                if simplify_color:
                    image.format = 'JPEG'
                setattr(material, slot, image)


def import_external_scene(path, on_progress):
    _validate_container(path)
    try:
        scene = trimesh.load_scene(path, file_type='glb', process=False)
    except (ValueError, OSError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError('无法读取 GLB 网格或内嵌贴图') from exc
    geometry = [scene.geometry[scene.graph[node][1]] for node in scene.graph.nodes_geometry]
    if not geometry or not all(isinstance(part, trimesh.Trimesh) and len(part.faces) for part in geometry):
        raise ValueError('GLB 中没有可用的三角网格')
    source_faces = sum(len(part.faces) for part in geometry)
    if source_faces > _MAX_FACES:
        raise ValueError('GLB 超过 400 万个三角面，请先减少面数')
    parts = list(normalize_scene(scene).dump())
    if not all(np.isfinite(part.vertices).all() for part in parts):
        raise ValueError('GLB 含有无效顶点')
    on_progress('检查导入网格', 20)
    source_indexed_watertight = all(part.is_watertight for part in parts)
    source_watertight = bool(_geometry_only(parts).is_watertight)
    if source_faces > _BROWSE_LIMIT:
        on_progress('保留纹理接缝并简化网格', 40)
        simplified = []
        for part in parts:
            target = max(320, round(_SIMPLIFY_TARGET * len(part.faces) / source_faces))
            result = _decimate(part, target) if len(part.faces) > target else part
            simplified.append(result)
        if source_watertight and not _geometry_only(simplified).is_watertight:
            raise ValueError('简化会破坏原模型的封闭表面，请换用面数较少的 GLB')
        parts = simplified
    on_progress('准备轻量化模型', 72)
    return normalize_scene(trimesh.Scene(parts)), {'sourceBytes': path.stat().st_size, 'sourceFaces': source_faces,
                                                  'sourceWatertight': source_watertight,
                                                  'sourceIndexedWatertight': source_indexed_watertight,
                                                  'optimized': source_faces > _BROWSE_LIMIT}
