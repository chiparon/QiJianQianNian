"""照片前景轮廓与前后镜像纹饰投影，保持照片颜色和上下方向。"""
import io
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label, map_coordinates

from . import config
from .foreground import remove_background

PHOTO_SURFACE_VERSION = 6


def segment_photo(image, *, keep_openings=False):
    alpha = np.asarray(remove_background(image))[:, :, 3]
    mask = binary_closing(alpha > (150 if keep_openings else 180), iterations=2)
    if not keep_openings:
        mask = binary_fill_holes(mask)
    regions, count = label(mask)
    if not count: raise ValueError('照片未提取到器物前景')
    sizes = np.bincount(regions.ravel()); sizes[0] = 0
    return regions == np.argmax(sizes)


def inspect_glaze(crop, mask):
    """Measure a low-chroma glaze, directional lighting, and a visible dark opening."""
    height, width = mask.shape
    y, x = np.indices(mask.shape)
    light = crop @ np.array([.2126, .7152, .0722])
    chroma = np.ptp(crop, axis=2)
    body = mask & (y > .22 * height) & (y < .79 * height)
    if body.sum() < 60:
        return {'lowTexture': False, 'sideShadow': False, 'opening': np.zeros_like(mask), 'light': light}
    low, median, high = np.quantile(light[body], [.15, .5, .78])
    mono = np.quantile(chroma[body], .92) < 25 and high >= 115
    left = body & (x > .12 * width) & (x < .42 * width)
    right = body & (x > .58 * width) & (x < .88 * width)
    side = left.any() and right.any() and abs(np.median(light[left]) - np.median(light[right])) > 18
    shade = mono and (side or high - low > 39)
    opening = np.zeros_like(mask)
    if mono:
        dark = mask & (y < .215 * height) & (x > .13 * width) & (x < .87 * width)
        regions, count = label(binary_closing(dark & (light < min(115, high * .60)), iterations=2))
        for index in range(1, count + 1):
            ry, rx = np.where(regions == index)
            if len(rx) < height * width * .003:
                continue
            span_x, span_y = np.ptp(rx), np.ptp(ry)
            if (.18 * width < span_x < .70 * width and .022 * height < span_y < .16 * height
                    and span_x > 2.2 * span_y and abs(rx.mean() / width - .5) < .12
                    and ry.mean() < .137 * height and np.median(light[ry, rx]) < .66 * median):
                opening = regions == index
                break
    return {'lowTexture': bool(mono), 'sideShadow': bool(shade), 'opening': opening, 'light': light,
            'target': float(high), 'rightShadow': bool(left.any() and right.any() and np.median(light[right]) < np.median(light[left]))}


def balance_glaze(crop, mask, safe, info):
    """Replace contaminated side pixels and compensate diffuse shade without blurring relief."""
    light, opening = info['light'], info['opening']
    height, width = mask.shape
    safe = safe & ~opening
    clean = safe.copy()
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        for left, right in edges.reshape(-1, 2):
            span = right - left
            if span < 18:
                continue
            core = np.median(light[y, left + span // 3:right - span // 3])
            window = max(2, round(span * .13))
            for edge in (slice(left, left + window), slice(right - window, right)):
                clean[y, edge] &= light[y, edge] >= core - max(19, core * .18)
    # Estimate the illumination only from glaze pixels. Do not borrow the dark cavity or background.
    sigma = (max(3, height * .056), max(3, width * .069))
    weights = gaussian_filter(clean.astype(float), sigma)
    field = gaussian_filter(np.where(clean, light, 0), sigma) / np.maximum(weights, 1e-5)
    offset = np.clip(info['target'] - field, 0, 145) * (.84 if info['sideShadow'] else .26)
    corrected = np.clip(crop.astype(float) + offset[:, :, None], 0, 255)
    if opening.any():
        # The dark opening is exterior UV's excluded source, regardless of the inferred mesh depth.
        y_open, x_open = np.where(opening)
        rim_rows = slice(min(height - 1, y_open.max() + 3), min(height, y_open.max() + max(9, height // 12)))
        rim_columns = slice(x_open.min(), x_open.max() + 1)
        band = corrected[rim_rows, rim_columns][clean[rim_rows, rim_columns]]
        fallback = np.median(band, axis=0) if len(band) else np.median(corrected[clean], axis=0)
        corrected[opening] = fallback
        clean |= opening
    return corrected, clean


def photo_surface(image, mask=None, size=1536, *, neutral_glaze=False):
    """纹理u=0/1对应正面中心，v=1对应器口；背面关于z=0平面镜像。"""
    image = image.convert('RGB')
    image.thumbnail((1024,1536))
    mask = segment_photo(image) if mask is None else np.asarray(mask,dtype=bool)
    if mask.shape != (image.height,image.width): raise ValueError('前景与照片尺寸不一致')
    ys, _ = np.where(mask)
    if not len(ys): raise ValueError('照片没有前景')
    top,bottom = int(ys.min()),int(ys.max())
    height = bottom-top
    if height<20: raise ValueError('照片轮廓高度不足')
    rows=np.arange(top,bottom+1)
    left=np.zeros(len(rows));right=np.zeros(len(rows));valid=[]
    for i,row in enumerate(rows):
        indices=np.flatnonzero(mask[row])
        if len(indices):left[i],right[i]=indices[0],indices[-1];valid.append(i)
    left=np.interp(np.arange(len(rows)),valid,left[valid])
    right=np.interp(np.arange(len(rows)),valid,right[valid])
    widths=right-left+1
    profile=[]
    for row in np.linspace(bottom,top,128):
        index=row-top
        lo,hi=max(0,int(index)-2),min(len(rows),int(index)+3)
        profile.append([round(float(np.median(widths[lo:hi])/2*30/height),4),round(float((bottom-row)*30/height),4)])
    sample_y=np.linspace(top,bottom,size)
    l=np.interp(sample_y,rows,left)[:,None]
    r=np.interp(sample_y,rows,right)[:,None]
    angle = np.linspace(0, 2 * np.pi, size)
    pixels = np.asarray(image, dtype=np.float32)
    midpoint, radius = (l + r) / 2, (r - l) / 2

    def sample_photo(horizontal):
        x = midpoint + radius * horizontal
        y = np.broadcast_to(sample_y[:, None], x.shape)
        return np.stack([
            map_coordinates(channel, [y, x], order=1, mode='nearest')
            for channel in np.moveaxis(pixels, -1, 0)
        ], axis=-1)

    angles = np.sin(angle)
    if neutral_glaze:
        # The unseen flanks use the same height band with sampling kept inside the observed glaze.
        safe = np.clip((np.abs(angles) - .50) / .50, 0, 1)
        sampled = sample_photo(angles * (1 - .49 * safe**2))
    else:
        sampled = sample_photo(angles)
    for direction, middle in [(1, np.pi / 2), (-1, 3 * np.pi / 2)]:
        offset = (angle - middle) / np.radians(32)
        band = np.abs(offset) < 1
        local = offset[band]
        # Carry one continuous strip of the nearby motif across each seam.
        # Feather its edges into the original projection on both sides.
        neighbor = sample_photo(direction * (.50 + .05 * local if neutral_glaze else .79 + .105 * local))
        taper = np.clip((1 - np.abs(local)) / .8, 0, 1)
        weight = (taper * taper * (3 - 2 * taper))[None, :, None]
        sampled[:, band] += (neighbor - sampled[:, band]) * weight
    atlas_image=Image.fromarray(np.round(sampled).astype(np.uint8))
    # JPEG 带有格式信息，glTF 导出将其嵌入为压缩纹理。
    buffer=io.BytesIO();atlas_image.save(buffer,format='JPEG',quality=94,subsampling=0)
    atlas_image=Image.open(io.BytesIO(buffer.getvalue()))
    return profile,atlas_image,{'version':PHOTO_SURFACE_VERSION,'coverage':'symmetric-full','method':'正面照片投影、背面镜像及侧面纹路过渡','sourceBounds':[int(left.min()),top,int(right.max()),bottom]}


def profile_mesh(profile,segments=128):
    points=np.asarray(profile,dtype=float)
    theta=np.linspace(0,2*np.pi,segments+1)
    radius=points[:,0,None];height=points[:,1,None]
    vertices=np.stack([radius*np.sin(theta),np.broadcast_to(height,(len(points),segments+1)),radius*np.cos(theta)],axis=-1).reshape(-1,3)
    indices=np.arange(len(points)*(segments+1)).reshape(len(points),segments+1)
    a,b,c,d=indices[:-1,:-1],indices[:-1,1:],indices[1:,1:],indices[1:,:-1]
    faces=np.concatenate([np.stack([a,b,c],axis=-1).reshape(-1,3),np.stack([a,c,d],axis=-1).reshape(-1,3)])
    return trimesh.Trimesh(vertices=vertices,faces=faces,process=False)


def apply_photo_texture(mesh,atlas,*,center_x=None):
    vertices=np.asarray(mesh.vertices)
    x = vertices[:, 0] if center_x is None else vertices[:, 0] - center_x
    u=np.mod(np.arctan2(x,vertices[:,2])/(2*np.pi),1)
    return attach_wrapped_photo_texture(mesh, atlas, u, preserve_normals=center_x is not None)


def attach_wrapped_photo_texture(mesh, atlas, u, *, preserve_normals=True):
    vertices=np.asarray(mesh.vertices)
    lo,hi=mesh.bounds[:,1]
    v=(vertices[:,1]-lo)/(hi-lo)
    uv=np.column_stack([u,v])
    faces=mesh.faces.copy()
    face_u=u[faces]
    seams=np.flatnonzero(np.ptp(face_u,axis=1)>.5)
    duplicate={};extra_vertices=[];extra_uv=[]
    for face_id in seams:
        for corner,vertex_id in enumerate(faces[face_id]):
            if u[vertex_id]>=.5:continue
            if vertex_id not in duplicate:
                duplicate[vertex_id]=len(vertices)+len(extra_vertices)
                extra_vertices.append(vertices[vertex_id]);extra_uv.append(uv[vertex_id]+[1,0])
            faces[face_id,corner]=duplicate[vertex_id]
    if extra_vertices:
        vertices=np.vstack([vertices,extra_vertices]);uv=np.vstack([uv,extra_uv])
    textured=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if preserve_normals:
        normals = mesh.vertex_normals
        textured.vertex_normals = np.vstack([normals, normals[list(duplicate)]])
    return attach_photo_texture(textured, atlas, uv)


def attach_photo_texture(mesh, atlas, uv):
    material=trimesh.visual.material.PBRMaterial(name='Visible photograph',baseColorTexture=atlas,
        baseColorFactor=[1.,1.,1.,1.],metallicFactor=0.,roughnessFactor=.9,doubleSided=True)
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=uv,material=material)
    return mesh


def sample_mesh_colors(mesh, points, faces):
    """Read base color at mesh samples, including interpolated cavity vertex colors."""
    visual = mesh.visual
    material = getattr(visual, 'material', None)
    triangles = mesh.faces[faces]
    if visual.kind == 'vertex':
        weights = trimesh.triangles.points_to_barycentric(mesh.vertices[triangles], points)
        return np.einsum('nv,nvi->ni', weights, visual.vertex_colors[triangles, :3])
    if material is None:
        if visual.kind == 'face':
            return visual.face_colors[faces, :3]
        return np.broadcast_to([210, 201, 181], (len(points), 3))
    uv = getattr(visual, 'uv', None)
    texture = getattr(material, 'baseColorTexture', None)
    if texture is None:
        texture = getattr(material, 'image', None)
    if texture is not None and uv is not None and len(uv) == len(mesh.vertices):
        weights = trimesh.triangles.points_to_barycentric(mesh.vertices[triangles], points)
        sample_uv = np.einsum('nvi,nv->ni', uv[triangles], weights)
        colors = trimesh.visual.color.uv_to_color(sample_uv, texture)[:, :3]
        factor = getattr(material, 'baseColorFactor', None)
        if getattr(material, 'baseColorTexture', None) is not None and factor is not None:
            multiplier = trimesh.visual.color.to_float(factor[:3])
            if not np.all(multiplier == 1):
                linear = trimesh.visual.color.srgb_to_linear(colors)
                colors = trimesh.visual.color.linear_to_srgb(linear * multiplier) * 255
        return colors
    return np.broadcast_to(material.main_color[:3], (len(points), 3))


def glaze_cavity(scene, mouth):
    """Split off inner faces so the existing outer UVs and image maps remain intact."""
    from .mouth_cavity import cavity_faces, geometry_parts

    parts = geometry_parts(scene)
    selections = [(part, cavity_faces(part, mouth)) for part in parts]
    samples = []
    for part, inner in selections:
        centers = part.triangles_center
        radius = np.linalg.norm((centers[:, [0, 2]] - mouth.center) / mouth.outer, axis=1)
        lip = np.flatnonzero(~inner & (centers[:, 1] >= mouth.rim - .045 * mouth.height) & (radius > .74) & (radius < 1.14))
        if len(lip):
            lip = lip[::max(1, len(lip) // 2500)]
            samples.append(sample_mesh_colors(part, centers[lip], lip))
    color = np.array([236., 232., 222.])
    if samples:
        rgb = np.vstack(samples)
        light = rgb.mean(axis=1)
        porcelain = (np.ptp(rgb, axis=1) < 55) & (light > np.quantile(light, .55))
        if porcelain.any():
            sample = np.median(rgb[porcelain], axis=0)
            color = np.maximum(.35 * color + .65 * (.36 * sample + .64 * sample.mean()), 214.)

    result = []
    for part, inner in selections:
        if not inner.any():
            result.append(part)
            continue
        outer = part.submesh([np.flatnonzero(~inner)], append=True, repair=False) if (~inner).any() else None
        if outer is not None:
            result.append(outer)
        inside = part.submesh([np.flatnonzero(inner)], append=True, repair=False)
        scale = np.clip((mouth.rim - inside.vertices[:, 1]) / max(mouth.rim - mouth.floor, .01), 0, 1)
        smooth = scale**2 * (3 - 2 * scale)
        shade = 1 - .18 * smooth
        rgba = np.column_stack([shade[:, None] * color[None, :], np.full(len(scale), 255)]).round().astype(np.uint8)
        material = trimesh.visual.material.PBRMaterial(
            name='Interior glaze',
            baseColorFactor=[1., 1., 1., 1.],
            metallicFactor=0.,
            roughnessFactor=.45,
            doubleSided=True,
        )
        inside.visual = trimesh.visual.ColorVisuals(mesh=inside, vertex_colors=rgba)
        inside.visual.material = material
        result.append(inside)
    return trimesh.Scene(result)


def export_photo_model(mesh,path):
    from pygltflib import GLTF2
    path=Path(path)
    temporary=path.with_name(f'.{path.stem}.building.glb')
    try:
        mesh.export(str(temporary))
        gltf=GLTF2().load_binary(str(temporary))
        for material in gltf.materials:
            material.extensions={**(material.extensions or {}),'KHR_materials_unlit':{}}
        gltf.extensionsUsed=list(dict.fromkeys([*(gltf.extensionsUsed or []),'KHR_materials_unlit']))
        gltf.save_binary(str(temporary))
        for retry in range(5):
            try:
                temporary.replace(path)
                break
            except OSError:
                if retry==4:raise
                time.sleep(.2)
    finally:
        if temporary.exists():temporary.unlink()


def collection_surface(artifact,media):
    from .catalog_handles import CATALOG_HANDLES, build_catalog_handle_mesh, prepare_catalog_surface
    from .catalog_mouths import CATALOG_MOUTHS, build_catalog_vessel
    from .catalog_texture import catalog_texture_version, texture_catalog_mesh
    from .uncertainty import compute_coarse_shape
    image_path=Path(media)/f'{artifact["id"]}.jpg'
    handles = CATALOG_HANDLES.get(artifact['id'])
    with Image.open(image_path) as image:
        surface = prepare_catalog_surface(image, handles)
    mouth = CATALOG_MOUTHS.get(artifact['id'])
    if handles:
        mesh = build_catalog_handle_mesh(surface, handles, mouth)
    elif mouth:
        mesh = build_catalog_vessel(surface, mouth)
    else:
        mesh = surface.build_mesh()
    profile = compute_coarse_shape(mesh, n=128)
    model_method = '馆藏正面轮廓复原 · 厚度估计'
    if mouth:
        if handles:
            preview = mesh.simplify_quadric_decimation(face_count=52000)
            if preview.is_watertight and preview.euler_number == mesh.euler_number:
                mesh = preview
        mesh = texture_catalog_mesh(mesh, surface, handles, mouth=mouth)
        surface.projection.update(
            version=catalog_texture_version(mouth),
            method='正面照片投影、侧面纹样补全与器口独立贴图',
            mouth='open' if mouth.opening else 'covered',
        )
        model_method = '馆藏照片复原 · 口沿校准与内壁估计' if mouth.opening else '馆藏照片复原 · 保留可见盖形'
    else:
        if len(mesh.faces) > 24000:
            mesh = mesh.simplify_quadric_decimation(face_count=24000)
        mesh = surface.texture(mesh)
    mesh.visual.material.baseColorTexture.save(Path(media)/f'{artifact["id"]}.texture.jpg',quality=95,subsampling=0)
    export_photo_model(mesh,Path(media)/f'{artifact["id"]}.glb')
    from .morphology import measure_profile
    return {**artifact,'shape':profile,'params':measure_profile(profile),
        'modelUrl':f'/media/{artifact["id"]}.glb?v=photo-{surface.projection["version"]}',
        'textureProjection':surface.projection,'modelMethod':model_method}


def retouch_collection_texture(artifact, media):
    from .catalog_handles import CATALOG_HANDLES, prepare_catalog_surface
    from .catalog_mouths import CATALOG_MOUTHS
    from .catalog_texture import catalog_atlas, catalog_texture_version
    existing = artifact.get('textureProjection') or {}
    registered_mouth = existing.get('mouth') is not None
    if not registered_mouth and existing.get('geometry') == 'front-silhouette':
        raise ValueError('此模型采用正面投影，侧面纹饰过渡适用于环绕纹理模型。')
    name = artifact['id']
    spec = CATALOG_HANDLES.get(name) if registered_mouth else None
    mouth = CATALOG_MOUTHS.get(name) if registered_mouth else None
    version = catalog_texture_version(mouth)
    if mouth and mouth.profile and existing.get('version') != version:
        return collection_surface(artifact, media)
    with Image.open(Path(media) / f'{name}.jpg') as image:
        surface = prepare_catalog_surface(image, spec)
    mesh_path = Path(media) / f'{name}.glb'
    mesh = trimesh.load_mesh(mesh_path, process=False)
    mesh = attach_photo_texture(mesh, catalog_atlas(surface, spec, mouth=mouth), mesh.visual.uv)
    export_photo_model(mesh, mesh_path)
    mesh.visual.material.baseColorTexture.save(Path(media) / f'{name}.texture.jpg', quality=95, subsampling=0)
    return {
        **artifact,
        'modelUrl': f'/media/{name}.glb?v=photo-{version}',
        'textureProjection': {
            **existing,
            'version': version,
            'sourceBounds': surface.projection['sourceBounds'],
            'method': '正面照片投影、侧面纹样补全与器口独立贴图' if mouth
                      else '正面照片投影、侧面连续纹样补全与背面估计',
        },
    }
