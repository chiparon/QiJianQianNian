"""Lightweight photo-guided cleanup for the single-image reconstruction engines."""
from dataclasses import dataclass
import io

import numpy as np
import trimesh
from PIL import Image
from trimesh.smoothing import filter_taubin, laplacian_calculation

from .config import DISPLAY_HEIGHT
from .catalog_texture import angular_photo_atlas
from .photo_surface import attach_photo_texture, attach_wrapped_photo_texture
from .upload_body import photo_profile


UPLOAD_SURFACE_VERSION = 13
QUICK_SURFACE_VERSION = 14
UPLOAD_MOUTH_CHART_WIDTH = 112


def smooth_quick_mesh(mesh, *, passes=8):
    """Reduce small spikes with a bounded, nonshrinking local filter."""
    original = np.asarray(mesh.vertices)
    smoothed = mesh.copy()
    neighbors = laplacian_calculation(smoothed, equal_weight=True)
    filter_taubin(smoothed, lamb=.53, nu=.54, iterations=passes, laplacian_operator=neighbors)
    delta = smoothed.vertices - original
    # Limit movement at sparsely triangulated features as well as smooth walls.
    distance = np.linalg.norm(delta, axis=1)
    smoothed.vertices = original + delta * np.minimum(1, .40 / np.maximum(distance, 1e-8))[:, None]
    return smoothed


@dataclass(frozen=True)
class Opening:
    center: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    height: float
    floor: float


def _top_hits(mesh, points):
    """Intersect short vertical rays with the top part of the generated mesh."""
    triangles = mesh.triangles
    triangles = triangles[triangles[:, :, 1].max(axis=1) > DISPLAY_HEIGHT * .5]
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    area = e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0]
    valid = np.abs(area) > 1e-10
    e1, e2, a, area = e1[valid], e2[valid], a[valid], area[valid]
    hits = []
    for point in points:
        x, z = (point - a[:, [0, 2]]).T
        u = (x * e2[:, 2] - z * e2[:, 0]) / area
        v = (e1[:, 0] * z - e1[:, 2] * x) / area
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        heights = a[inside, 1] + u[inside] * e1[inside, 1] + v[inside] * e2[inside, 1]
        hits.append(heights.max(initial=DISPLAY_HEIGHT * .5))
    return np.asarray(hits)


def find_opening(mesh):
    """Require nested closed rim sections and a recessed center before adjusting a mouth."""
    for height in (29.45, 29.05, 28.65):
        section = mesh.section(plane_normal=[0, 1, 0], plane_origin=[0, height, 0])
        if section is None:
            continue
        rings = [path[:, [0, 2]] for path in section.discrete if len(path) > 8]
        rings.sort(key=lambda ring: np.prod(np.ptp(ring, axis=0)), reverse=True)
        if len(rings) < 2:
            continue
        shell, hollow = rings[:2]
        exterior = np.array([shell.min(axis=0), shell.max(axis=0)])
        interior = np.array([hollow.min(axis=0), hollow.max(axis=0)])
        center = interior.mean(axis=0)
        outer = np.ptp(exterior, axis=0) / 2
        inner = np.ptp(interior, axis=0) / 2
        if not (np.all(inner > .25) and np.all(inner < outer * .94)
                and np.all(np.abs(center - exterior.mean(axis=0)) < outer * .30)
                and np.all(exterior[0] < interior[0]) and np.all(interior[1] < exterior[1])):
            continue
        offsets = np.array([[0, 0], [.36, 0], [-.36, 0], [0, .36], [0, -.36]])
        hits = _top_hits(mesh, center + offsets * inner)
        if hits.max() < height - .60:
            return Opening(center, outer, inner, height, float(np.median(hits)))
    return None


def fit_opening(mesh, surface, mouth):
    """Fit a confirmed lip locally to the photographed width and level its plane."""
    if mouth is None:
        return mesh
    vertices = np.asarray(mesh.vertices)
    xz = vertices[:, [0, 2]]
    y = vertices[:, 1]
    depth = DISPLAY_HEIGHT - y
    xy = (xz - mouth.center) / mouth.outer
    radial = np.linalg.norm(xy, axis=1)
    rim = (depth < 1.0) & (radial > .76) & (radial < 1.17)
    if np.count_nonzero(rim) < 20:
        return mesh

    # Fit tilt to the annulus; keep the adjustment local to the upper neck.
    offset = xz[rim] - mouth.center
    tilt, *_ = np.linalg.lstsq(offset, y[rim] - np.mean(y[rim]), rcond=None)
    angular_tilt = np.clip((xz - mouth.center) @ tilt, -.40, .40)
    shoulder = np.clip(1 - depth / 3.0, 0, 1)
    shoulder = shoulder**2 * (3 - 2 * shoulder)

    cols = np.where(surface.mask[:max(3, surface.mask.shape[0] // 42)].any(axis=0))[0]
    left, right = (cols[[0, -1]] / (surface.mask.shape[1] - 1) - .5) * surface.width
    target_center = (left + right) / 2
    target_radius = (right - left) / 2
    scale_x = np.clip(target_radius / mouth.outer[0], .9, 1.12)
    center_x = np.clip(target_center - mouth.center[0], -.45, .45)

    fitted = mesh.copy()
    points = vertices.copy()
    points[:, 0] += shoulder * (center_x + (scale_x - 1) * (vertices[:, 0] - mouth.center[0]))
    points[:, 1] -= shoulder * angular_tilt
    points[:, 1] *= DISPLAY_HEIGHT / points[:, 1].max()
    fitted.vertices = points
    return fitted


def _cavity_sections(mesh, mouth, heights):
    """Separate the inner and outer walls as their radii change down the neck."""
    levels = np.linspace(mouth.floor + .12, mouth.height, 8)
    paths = mesh.section_multiplane(
        plane_origin=[0, 0, 0], plane_normal=[0, 1, 0], heights=levels,
    )
    limits = np.full((len(levels), 2), np.nan)
    for i, path in enumerate(paths):
        if path is None:
            continue
        loops = [loop[:, [0, 2]] for loop in path.to_3D().discrete if len(loop) > 8]
        extents = sorted((np.ptp(loop, axis=0) / 2 for loop in loops),
                         key=np.prod, reverse=True)
        if len(extents) >= 2 and np.all(extents[1] < extents[0] * .97):
            limits[i] = .55 * extents[0] + .45 * extents[1]
    valid = np.isfinite(limits[:, 0])
    if not valid.any():
        return np.broadcast_to((mouth.outer + mouth.inner) / 2, (len(heights), 2))
    return np.column_stack([np.interp(heights, levels[valid], limit[valid]) for limit in limits.T])


def upload_exterior_atlas(surface, *, quick=False, handle_band=None):
    if not quick:
        return angular_photo_atlas(surface, size=960, side_slope=.0105)
    side_bounds = None
    if handle_band is not None:
        w = surface.mask.shape[1]
        original = (photo_profile(surface) / surface.width + .5) * (w - 1)
        side_bounds = original + (handle_band.bounds - original) * handle_band.weight[:, None]
    return angular_photo_atlas(surface, size=960, side_slope=.009, side_bounds=side_bounds, side_limit=.86)


def _exterior_angles(mesh, surface):
    """Keep x-accurate front texels and use angle at the two grazing sides."""
    x, y, z = mesh.vertices.T
    profile = photo_profile(surface)
    row = np.clip((1 - y / DISPLAY_HEIGHT) * (len(profile) - 1), 0, len(profile) - 1)
    left, right = [np.interp(row, np.arange(len(profile)), edge) for edge in profile.T]
    center_x = (left + right) / 2
    radius = np.maximum((right - left) / 2, .1)
    sections = 72
    index = np.clip(np.floor(y / DISPLAY_HEIGHT * sections).astype(int), 0, sections - 1)
    front = np.full(sections, -np.inf)
    rear = np.full(sections, np.inf)
    np.maximum.at(front, index, z)
    np.minimum.at(rear, index, z)
    present = np.isfinite(front)
    center = np.interp(np.arange(sections), np.flatnonzero(present), (front[present] + rear[present]) / 2)
    depth = z - np.interp(y, (np.arange(sections) + .5) * DISPLAY_HEIGHT / sections, center)
    angle = np.arctan2(x - center_x, depth)
    deviation = np.arctan2(x - center_x, abs(depth))
    planar = np.arcsin(np.clip((x - center_x) / radius, -1, 1))
    weight = np.clip((np.radians(69) - abs(deviation)) / np.radians(27), 0, 1)
    angle += np.where(depth >= 0, 1, -1) * (planar - deviation) * weight**2 * (3 - 2 * weight)
    return np.mod(angle / (2 * np.pi), 1)


def upload_texture(mesh, surface, mouth, exterior=None, *, handle_band=None):
    """Wrap external motifs and keep separate, subdued glaze inside the lip."""
    if exterior is None:
        exterior = upload_exterior_atlas(surface)
    width, height = exterior.size
    chart_width = UPLOAD_MOUTH_CHART_WIDTH
    gutter = width // 2
    chart_start = width + gutter
    handle_start = chart_start + chart_width
    handle_width = width // 2 if handle_band is not None else 0
    atlas_width = handle_start + handle_width
    body = np.asarray(surface.atlas)
    photo_height, photo_width = body.shape[:2]
    photo_y = max(2, photo_height // 53)
    x, y, _ = mesh.vertices.T
    outer = attach_wrapped_photo_texture(mesh, exterior, _exterior_angles(mesh, surface))
    uv = outer.visual.uv.copy()
    uv[:, 0] = (.5 + uv[:, 0] * (width - 1)) / atlas_width
    uv[:, 1] = (.5 + uv[:, 1] * (height - 1)) / height
    face_y = mesh.triangles_center[:, 1]
    normals = mesh.face_normals
    cap = (face_y > DISPLAY_HEIGHT - .5) & (normals[:, 1] > .52)
    depth = DISPLAY_HEIGHT - y
    ramp = np.ones((height, 1, 1))
    if mouth is not None:
        face_xz = mesh.triangles_center[:, [0, 2]] - mouth.center
        limits = _cavity_sections(mesh, mouth, face_y)
        radius = np.linalg.norm(face_xz / limits, axis=1)
        outward = (normals[:, [0, 2]] * face_xz).sum(axis=1) / np.maximum(
            np.linalg.norm(face_xz, axis=1), 1e-8,
        )
        inner = (radius < 1) & (face_y >= mouth.floor - .65) & (
            (outward < -.10) | (normals[:, 1] > .32)
        )
        cap |= inner
        throat = max(1, DISPLAY_HEIGHT - mouth.floor)
        ramp = (.32 + .68 * np.exp(-np.linspace(0, 1, height) * 4))[:, None, None]
        depth = depth / throat
    else:
        # The engine can leave an irregular, shallow recess without a
        # confirmed opening. Keep color projection off its upward floor.
        near_top = (y > DISPLAY_HEIGHT - 1.4)
        if near_top.sum() >= 8:
            rim = mesh.vertices[near_top][:, [0, 2]]
            p10, p90 = np.percentile(rim, [10, 90], axis=0)
            center = (p10 + p90) / 2
            extent = np.maximum((p90 - p10) / 2, .2)
            relative = (mesh.triangles_center[:, [0, 2]] - center) / extent
            cap |= ((face_y > DISPLAY_HEIGHT - 2.4) & (normals[:, 1] > .58)
                    & ((relative**2).sum(axis=1) < 1.08))
        depth = np.clip(depth / 3.6, 0, 1)

    # Pick nearby glaze without imprinting the vessel's exterior patterns inside.
    shade = np.median(body[photo_y:photo_y * 2, photo_width // 3:2 * photo_width // 3], axis=(0, 1))
    lip = Image.fromarray(body[photo_y // 2:photo_y + 2]).resize((chart_width, 1), Image.Resampling.BOX)
    near_rim = np.exp(-np.linspace(0, 1, height) * 15)[:, None, None]
    gradient = (shade + (np.asarray(lip) - shade) * near_rim) * ramp
    atlas = Image.new("RGB", (atlas_width, height))
    atlas.paste(exterior)
    atlas.paste(exterior.crop((1, 0, gutter + 1, height)), (width, 0))
    atlas.paste(Image.fromarray(np.round(gradient).astype(np.uint8)), (chart_start, 0))
    if handle_band is not None:
        atlas.paste(surface.atlas.resize((handle_width, height), Image.Resampling.LANCZOS), (handle_start, 0))
    buffer = io.BytesIO()
    atlas.save(buffer, format="JPEG", quality=95, subsampling=0)

    faces = outer.faces.copy()
    indices, reverse = np.unique(mesh.faces[cap], return_inverse=True)
    faces[cap] = len(outer.vertices) + reverse.reshape(-1, 3)
    inner_uv = np.column_stack([
        (chart_start + .5 + np.clip(x[indices] / surface.width + .5, 0, 1) * (chart_width - 1)) / atlas.width,
        (.5 + (1 - np.clip(depth[indices], 0, 1)) * (height - 1)) / height,
    ])
    vertices = [outer.vertices, mesh.vertices[indices]]
    coords = [uv, inner_uv]
    lighting = [outer.vertex_normals, mesh.vertex_normals[indices]]
    if handle_band is not None:
        face_x, _, face_z = mesh.triangles_center.T
        lo, hi, weight = handle_band.at_height(face_y)
        source_x = (face_x / surface.width + .5) * (photo_width - 1)
        ear = ((source_x < lo) | (source_x > hi)) & (weight > .60) & ~cap
        ear &= abs(face_z) < handle_band.thickness + .4
        attached, reverse = np.unique(mesh.faces[ear], return_inverse=True)
        faces[ear] = len(outer.vertices) + len(indices) + reverse.reshape(-1, 3)
        vertices.append(mesh.vertices[attached])
        lighting.append(mesh.vertex_normals[attached])
        coords.append(np.column_stack([
            (handle_start + .5 + np.clip(x[attached] / surface.width + .5, 0, 1)
             * (handle_width - 1)) / atlas.width,
            (.5 + np.clip(y[attached] / DISPLAY_HEIGHT, 0, 1) * (height - 1)) / height,
        ]))
    textured = trimesh.Trimesh(vertices=np.vstack(vertices), faces=faces, process=False)
    used = np.unique(faces)
    textured.remove_unreferenced_vertices()
    textured.vertex_normals = np.vstack(lighting)[used]
    return attach_photo_texture(textured, Image.open(io.BytesIO(buffer.getvalue())), np.vstack(coords)[used])
