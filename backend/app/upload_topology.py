"""Recover upper attachments and openings with evidence from the upload."""
from dataclasses import dataclass

import cv2
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from skimage.measure import marching_cubes

from .config import DISPLAY_HEIGHT
from .upload_handles import photographed_handle_band, trim_handle_copies
from .upload_surface import find_opening


@dataclass(frozen=True)
class Lip:
    center: float
    radius: float
    status: str


def photo_lip(surface):
    """Estimate lip position and only classify clearly visible mouth features."""
    mask = surface.mask
    h, w = mask.shape
    upper = mask[:max(8, round(h * .16))]
    occupied = np.flatnonzero(upper.any(axis=1))
    left, right = np.array([np.flatnonzero(upper[y])[[0, -1]] for y in occupied]).T
    width = right - left
    head = occupied <= max(6, round(h * .028))
    lip_width = float(np.percentile(width[head], 80))
    usable = head & (width >= .85 * lip_width)
    center = float(np.median((left[usable] + right[usable]) / 2))
    status = "unknown"
    if lip_width >= 18:
        # Look for a continuous dark interior between the back and front rim,
        # not a single dark paint line on the outside of the neck.
        gray = np.asarray(surface.atlas, dtype=np.float32).mean(axis=2)
        x1, x2 = np.clip(np.rint(center + np.array([-.31, .31]) * lip_width).astype(int), 0, w)
        strip = gray[:min(len(upper), max(10, round(lip_width * .28))), x1:x2]
        band = np.median(strip, axis=1)
        dark_row = int(np.argmin(band))
        step = max(2, round(lip_width * .016))
        rear = band[:max(0, dark_row - step)]
        front = band[dark_row + step:]
        if rear.size and front.size and dark_row < .22 * lip_width:
            dark = strip[dark_row - step // 2:dark_row + step // 2 + 1]
            light = min(np.percentile(rear, 80), np.percentile(front, 80))
            if light - band[dark_row] >= 32 and np.mean(dark < light - 22) >= .82:
                status = "open"

        if status == "unknown":
            # A projecting lid widens towards its lower edge before stepping
            # back into the neck. Require both the flare and the step.
            for row in range(max(9, round(.055 * h)), round(.115 * h)):
                cap = width[(occupied >= row - 4) & (occupied < row)]
                neck = width[(occupied >= row + 2) & (occupied <= row + max(7, .016 * h))]
                if cap.size >= 3 and neck.size >= 4 and np.median(cap) > 1.18 * lip_width:
                    if np.median(neck) < .86 * np.median(cap):
                        status = "covered"
                        break
    factor = surface.width / (w - 1)
    return Lip((center - (w - 1) / 2) * factor, lip_width * factor / 2, status)


def _handle_holes(surface, lip):
    mask = surface.mask
    h, w = mask.shape
    holes, count = label(binary_fill_holes(mask) & ~mask)
    center = (lip.center / surface.width + .5) * (w - 1)
    result = []
    for index in range(1, count + 1):
        ys, xs = np.where(holes == index)
        if (len(ys) >= max(20, .00045 * h * w) and np.ptp(ys) >= .024 * h
                and np.ptp(xs) >= .025 * w and ys.min() > .045 * h
                and ys.max() < .46 * h and abs(xs.mean() - center) > .065 * w):
            result.append((ys, xs))
    return result


def visible_handle_holes(mesh, surface, holes):
    """Count apertures that a frontal ray can actually pass through."""
    if not holes:
        return []
    h, w = surface.mask.shape
    upper = max(rows.max() for rows, _ in holes) + 1
    projected = np.column_stack([
        (mesh.vertices[:, 0] / surface.width + .5) * (w - 1),
        (1 - mesh.vertices[:, 1] / DISPLAY_HEIGHT) * (h - 1),
    ])
    triangles = np.rint(projected).astype(np.int32)[mesh.faces]
    covered = np.zeros((upper, w), dtype=np.uint8)
    for triangle in triangles[triangles[:, :, 1].min(axis=1) < upper]:
        cv2.fillConvexPoly(covered, triangle, 1)
    return [bool(covered[rows, columns].mean() < .45) for rows, columns in holes]


def preview_preserves_openings(mesh, surface, handle_count, mouth_open):
    if handle_count:
        holes = _handle_holes(surface, photo_lip(surface))
        if sum(visible_handle_holes(mesh, surface, holes)) < handle_count:
            return False
    return not mouth_open or find_opening(mesh) is not None


def _signed(mask):
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)


def _mesh_volume(mesh, x, y, z, step):
    """Rasterize horizontal mesh sections using even–odd crossing counts."""
    height = mesh.vertices[:, 1]
    edges_y = height[mesh.faces]
    lo, hi = edges_y.min(axis=1), edges_y.max(axis=1)
    shape = (len(y), len(x), len(z))
    field = np.empty(shape, dtype=np.float32)
    for row, level in enumerate(y):
        local = np.flatnonzero((lo < level) & (hi > level))
        if not len(local):
            field[row] = -step
            continue
        cuts = trimesh.intersections.mesh_plane(
            mesh, [0, 1, 0], [0, level, 0], local_faces=local, cached_dots=height - level,
        )[:, :, [0, 2]]
        start, end = cuts.transpose(1, 0, 2)
        crossed = ((start[:, 1] > z[:, None]) != (end[:, 1] > z[:, None]))
        columns, segments = np.where(crossed)
        line = cuts[segments]
        offset = (z[columns] - line[:, 0, 1]) / (line[:, 1, 1] - line[:, 0, 1])
        intersections = line[:, 0, 0] + offset * (line[:, 1, 0] - line[:, 0, 0])
        rows = np.clip(np.ceil((intersections - x[0]) / step).astype(int), 0, len(x))
        grid = np.zeros((len(x) + 1, len(z)), dtype=np.uint16)
        np.add.at(grid, (rows, columns), 1)
        mask = grid.cumsum(axis=0)[:-1] % 2
        field[row] = _signed(mask) * step
    return field


def _restore_handles(field, surface, holes, x, y, z, step):
    foreground = surface.mask
    h, w = foreground.shape
    image_x = (x / surface.width + .5) * (w - 1)
    image_y = (1 - y / DISPLAY_HEIGHT) * (h - 1)
    ix = np.rint(image_x).astype(int)
    iy = np.rint(image_y).astype(int)
    valid = (iy[:, None] >= 0) & (iy[:, None] < h) & (ix >= 0) & (ix < w)
    silhouette = valid & foreground[np.ix_(iy.clip(0, h - 1), ix.clip(0, w - 1))]
    outline = _signed(silhouette) * step
    for rows, columns in holes:
        pad = max(4, .60 * np.ptp(rows))
        y1, y2 = rows.min() - pad, rows.max() + pad * .65
        x1, x2 = columns.min() - pad * 1.5, columns.max() + pad * 1.5
        height = np.minimum(image_y - y1, y2 - image_y) * DISPLAY_HEIGHT / (h - 1)
        width = np.minimum(image_x - x1, x2 - image_x) * surface.width / (w - 1)
        area = np.minimum(height[:, None], width)
        # The photograph fixes the opening in x/y; the generated neck gives
        # the depth of the handle's plane.
        y_mid = np.argmin(abs(image_y - rows.mean()))
        z_active = z[(field[y_mid] > 0).any(axis=0)]
        depth_center = (z_active[0] + z_active[-1]) / 2 if z_active.size else 0
        radius = np.clip(.29 * np.ptp(rows) * DISPLAY_HEIGHT / (h - 1), .44, 1.30)
        tube = np.sqrt(np.maximum(outline, 0) * radius).clip(0, radius)
        attachment = np.minimum(np.minimum(outline, area)[:, :, None],
                                tube[:, :, None] - abs(z - depth_center))
        np.maximum(field, attachment, out=field)

        opening = np.zeros_like(foreground)
        opening[rows, columns] = True
        cut = valid & opening[np.ix_(iy.clip(0, h - 1), ix.clip(0, w - 1))]
        np.minimum(field, (-_signed(cut) * step)[:, :, None], out=field,
                   where=(area > 0)[:, :, None])


def _reshape_mouth(field, mesh, lip, mouth, status, x, y, z, step):
    height = mesh.vertices[:, 1]
    rim = mesh.vertices[height > DISPLAY_HEIGHT - .9]
    depth = DISPLAY_HEIGHT - y
    zlo, zhi = np.percentile(rim[:, 2], [1, 99])
    center_z = mouth.center[1] if mouth else (zhi + zlo) / 2
    z_radius = np.clip((zhi - zlo) / 2, .52 * lip.radius, 1.20 * lip.radius)
    distance = np.hypot((x[:, None] - lip.center) / lip.radius, (z - center_z) / z_radius)
    scale = min(lip.radius, z_radius)
    if status == "open":
        length = np.clip(1.9 * lip.radius, 2.7, 8)
        # A steep photo projection can pinch or split the old top cross
        # section. Restore a continuous lip at the measured mouth width.
        collar_depth = np.clip(.38 * lip.radius, 1.05, 2.6)
        collar = np.minimum((1 - distance) * scale,
                            np.minimum(depth, collar_depth - depth)[:, None, None])
        np.maximum(field, collar, out=field)
        # Round the bottom of the estimated recess and leave room for the lip.
        inner = .73 * np.sqrt(np.maximum(1 - (np.maximum(depth, 0) / length)**2, 0))
        carve = np.minimum((inner[:, None, None] - distance) * scale,
                           (length - depth)[:, None, None])
        np.minimum(field, -carve, out=field)
    elif mouth is not None:
        rim_radius = min(.93, float(np.max(mouth.inner / mouth.outer)) + .14)
        fill = np.minimum((rim_radius - distance) * scale,
                          np.minimum(depth - step * .7, y - mouth.floor + .5)[:, None, None])
        np.maximum(field, fill, out=field)


def quick_handle_band(surface):
    lip = photo_lip(surface)
    return photographed_handle_band(surface, _handle_holes(surface, lip), lip)


def refine_upload_topology(mesh, surface, requested="auto", *, handle_band=None):
    """Return the corrected mesh, mouth state/evidence, and count of photo openings."""
    lip = photo_lip(surface)
    mouth = find_opening(mesh)
    status = lip.status if requested == "auto" else requested
    evidence = "photo" if requested == "auto" else "user"
    if status == "unknown":
        evidence = "uncertain"
    holes = _handle_holes(surface, lip)
    present = visible_handle_holes(mesh, surface, holes)
    missing = [hole for hole, opened in zip(holes, present) if not opened]
    repair_mouth = lip.radius > .45 and (
        (status == "open" and mouth is None) or (status == "covered" and mouth is not None)
    )
    if status == "open" and lip.radius <= .45 and mouth is None:
        status, evidence = "unknown", "uncertain"
    if not missing and not repair_mouth and handle_band is None:
        return mesh, mouth, status, evidence, sum(present)

    step = max(.137, mesh.extents.max() / 235, surface.width / 235)
    mn, mx = mesh.bounds
    x = np.arange(min(mn[0], -surface.width / 2) - 3 * step, max(mx[0], surface.width / 2) + 3 * step, step)
    y = np.arange(-2.5 * step, DISPLAY_HEIGHT + 3 * step, step)
    z = np.arange(mn[2] - 3 * step, mx[2] + 3 * step, step)
    # A lower face count keeps section rasterization predictable on fine meshes.
    proxy = mesh.simplify_quadric_decimation(face_count=65000) if len(mesh.faces) > 65000 else mesh
    field = _mesh_volume(proxy, x, y, z, step)
    if handle_band is not None:
        trim_handle_copies(field, handle_band, surface, x, y, z)
        _restore_handles(field, surface, holes, x, y, z, step)
    elif missing:
        _restore_handles(field, surface, missing, x, y, z, step)
    if repair_mouth:
        _reshape_mouth(field, mesh, lip, mouth, status, x, y, z, step)
    gaussian_filter(field, .66, output=field)
    if field.max() <= step * .07:
        return mesh, mouth, "unknown", "uncertain", sum(present)
    points, faces, _, _ = marching_cubes(field, level=step * .07, allow_degenerate=False)
    yy, xx, zz = points.T
    created = trimesh.Trimesh(
        vertices=np.column_stack([x[0] + xx * step, y[0] + yy * step, z[0] + zz * step]), faces=faces,
    )
    parts = created.split(only_watertight=False, repair=False)
    if not parts:
        return mesh, mouth, "unknown", "uncertain", sum(present)
    created = max(parts, key=lambda part: len(part.faces))
    created.fix_normals()
    created.vertices[:, 1] -= created.bounds[0, 1]
    created.vertices[:, 1] *= DISPLAY_HEIGHT / created.extents[1]
    trimmed = created.simplify_quadric_decimation(face_count=70000 if len(mesh.faces) < 65000 else 110000)
    if trimmed.is_watertight and trimmed.euler_number == created.euler_number:
        created = trimmed
    mouth = find_opening(created)
    if status != "unknown" and (mouth is not None) != (status == "open"):
        status, evidence = "unknown", "uncertain"
    restored = sum(visible_handle_holes(created, surface, holes))
    if not created.is_watertight or restored < sum(present):
        return mesh, find_opening(mesh), "unknown", "uncertain", sum(present)
    return created, mouth, status, evidence, restored
