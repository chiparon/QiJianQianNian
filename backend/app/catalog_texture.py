"""Wrap photographed motifs around estimated sides without averaging whole motifs."""
import io

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .catalog_mouths import calibrated_rim, exterior_source_rows, interior_floor, interior_radius, mouth_sections
from .config import DISPLAY_HEIGHT
from .photo_surface import apply_photo_texture, attach_photo_texture


CATALOG_TEXTURE_VERSION = 10


def catalog_texture_version(mouth):
    return 11 if mouth and mouth.profile else CATALOG_TEXTURE_VERSION


def _overlap_weight(first, second, entering):
    """Follow a low-disagreement seam in each overlap and feather only its edge."""
    height, width = first.shape[:2]
    columns = np.arange(width)
    delta = np.mean(np.abs(first - second), axis=2)
    center = (columns - (width - 1) / 2) / width
    cost = gaussian_filter(delta, (2, 1)) + 38 * center**2
    backtrack = np.zeros((height, width), dtype=np.int8)
    score = cost[0]
    for row in range(1, height):
        candidates = np.stack([
            np.r_[np.inf, score[:-1] + 1.2],
            score,
            np.r_[score[1:] + 1.2, np.inf],
        ])
        step = candidates.argmin(axis=0)
        backtrack[row] = step - 1
        score = cost[row] + candidates[step, columns]
    seam = np.empty(height, dtype=int)
    seam[-1] = score.argmin()
    for row in range(height - 1, 0, -1):
        seam[row - 1] = seam[row] + backtrack[row, seam[row]]
    offset = columns[None, :] - seam[:, None]
    weight = np.clip(.5 + (offset if entering else -offset) / 7, 0, 1)
    weight[:, 0] = 0 if entering else 1
    weight[:, -1] = 1 if entering else 0
    return weight[:, :, None]


def _row_extents(surface, spec):
    mask = surface.mask
    _, top, _, _ = surface.projection['sourceBounds']
    rows, columns = np.where(mask)
    rows_present = np.unique(rows)
    left = np.full(mask.shape[0], mask.shape[1])
    right = np.full(mask.shape[0], -1)
    np.minimum.at(left, rows, columns)
    np.maximum.at(right, rows, columns)
    y = np.arange(mask.shape[0])
    left = np.interp(y, rows_present, left[rows_present])
    right = np.interp(y, rows_present, right[rows_present])
    if spec:
        origin = surface.projection['sourceBounds'][0]
        levels, body_left, body_right = np.asarray(spec['shoulder']).T
        covered = (y + top >= levels[0]) & (y + top <= levels[-1])
        left[covered] = np.interp(y[covered] + top, levels, body_left) - origin
        right[covered] = np.interp(y[covered] + top, levels, body_right) - origin
    return left, right


def angular_photo_atlas(surface, spec=None, size=1536, mouth=None, *,
                        side_slope=.0075, side_bounds=None, side_limit=.96):
    pixels = np.asarray(surface.atlas, dtype=np.float32)
    photo_height = pixels.shape[0]
    left, right = _row_extents(surface, spec)
    depth = np.linspace(0, photo_height - 1, size)
    row = depth
    if mouth:
        top = surface.projection['sourceBounds'][1]
        row = exterior_source_rows(row + top, top, mouth) - top
    center = np.interp(row, np.arange(photo_height), (left + right) / 2)[:, None]
    radius = np.interp(row, np.arange(photo_height), (right - left) / 2)[:, None]
    if mouth and mouth.profile:
        # Top rows in the photo include the shoulder at either end of the lip.
        # Sample inside the measured neck width until the neck reaches the body.
        sections, neck_centers, neck_radii = mouth_sections(surface, mouth)
        weight = np.clip((42 - depth) / 27, 0, 1)[:, None]
        weight = weight**2 * (3 - 2 * weight)
        origin = surface.projection['sourceBounds'][0]
        lip_center = np.interp(depth + top, sections, neck_centers)[:, None] - origin
        lip_radius = np.interp(depth + top, sections, neck_radii)[:, None] * .97
        center += (lip_center - center) * weight
        radius += (np.minimum(lip_radius, radius) - radius) * weight
    def sample(fraction, midpoint=center, half_width=radius):
        x = midpoint + half_width * fraction
        y = np.broadcast_to(row[:, None], x.shape)
        return np.stack([
            map_coordinates(channel, [y, x], order=1, mode='nearest')
            for channel in np.moveaxis(pixels, -1, 0)
        ], axis=-1)

    angles = np.linspace(0, 360, size)
    atlas = sample(np.sin(np.radians(angles)))
    side_center, side_radius = center, radius
    if side_bounds is not None:
        inner_left, inner_right = [np.interp(row, np.arange(photo_height), edge)[:, None]
                                   for edge in side_bounds.T]
        side_center = (inner_left + inner_right) * .5
        side_radius = (inner_right - inner_left) * .5
    for middle, direction in ((90, 1), (270, -1)):
        offset = angles - middle
        side = np.flatnonzero(np.abs(offset) <= 43)
        front = offset[side] < -19
        rear = offset[side] > 19
        # One continuous photograph strip crosses each side. Its detail is
        # sampled at a steady rate, even at the point tangent to the camera.
        patch = sample(direction * np.minimum(side_limit, .67 + side_slope * offset[side]),
                       side_center, side_radius)
        original = atlas[:, side]
        original_low = gaussian_filter(original, (7, 10, 0))
        patch_low = gaussian_filter(patch, (7, 10, 0))
        for overlap, entering in ((front, True), (rear, False)):
            a, b = original[:, overlap], patch[:, overlap]
            pattern_weight = _overlap_weight(a, b, entering)
            tone_weight = np.linspace(0, 1, a.shape[1])[None, :, None]
            tone_weight = tone_weight**2 * (3 - 2 * tone_weight)
            if not entering:
                tone_weight = 1 - tone_weight
            a_low, b_low = original_low[:, overlap], patch_low[:, overlap]
            detail = a - a_low + (b - b_low - a + a_low) * pattern_weight
            patch[:, overlap] = a_low + (b_low - a_low) * tone_weight + detail
        atlas[:, side] = patch
    return Image.fromarray(np.clip(np.rint(atlas), 0, 255).astype(np.uint8))


def texture_catalog_mesh(mesh, surface, spec=None, *, size=1536, mouth=None):
    """Use separate texture charts for the exterior, attachments and inside."""
    atlas = catalog_atlas(surface, spec, size=size, mouth=mouth)
    if spec or mouth:
        mouth_start = size + size // 2 + (size // 2 if spec else 0)
        mesh = _texture_charts(mesh, surface, spec, mouth, atlas, size, size // 2, mouth_start)
    return attach_photo_texture(mesh, atlas, mesh.visual.uv)


def catalog_atlas(surface, spec=None, *, size=1536, mouth=None):
    angular = angular_photo_atlas(surface, spec, size, mouth)
    if not spec and not mouth:
        atlas = angular
    else:
        # Angular seam UVs can extend beyond one revolution on duplicated faces.
        # Repeat that part of the texture before starting the attachment chart.
        gutter = size // 2
        attachment_width = size // 2 if spec else 0
        mouth_strip = _mouth_texture(angular, mouth, surface) if mouth else None
        mouth_start = size + gutter + attachment_width
        atlas = Image.new('RGB', (mouth_start + (mouth_strip.width if mouth_strip else 0), size))
        atlas.paste(angular)
        atlas.paste(angular.crop((1, 0, gutter + 1, size)), (size, 0))
        if spec:
            inset = surface.atlas.resize((attachment_width, size), Image.Resampling.LANCZOS)
            atlas.paste(inset, (size + gutter, 0))
        if mouth_strip:
            atlas.paste(mouth_strip, (mouth_start, 0))
    buffer = io.BytesIO()
    atlas.save(buffer, format='JPEG', quality=95, subsampling=0)
    return Image.open(io.BytesIO(buffer.getvalue()))


def _mouth_texture(angular, mouth, surface):
    """Continue the photo's lip colors over the rim and shade the estimated cavity."""
    pixels = np.asarray(angular, dtype=np.float32)
    size = angular.height
    width = size // 3
    rim = np.asarray(angular.crop((0, 0, size, 4)).resize((width, 1), Image.Resampling.BOX))[0]
    glaze = np.median(pixels[:max(4, size // 140)], axis=(0, 1))
    left, top, _, bottom = surface.projection['sourceBounds']
    if mouth.inner_row:
        center = (mouth.left + mouth.right) // 2 - left
        span = mouth.opening // 6
        row = mouth.inner_row - top
        glaze = np.median(np.asarray(surface.atlas)[row:row + 2, center - span:center + span], axis=(0, 1))
    depth = np.linspace(0, 1, size)[:, None, None]
    if mouth.profile:
        depth *= interior_floor(top, bottom, mouth) - top
        lip = np.exp(-(np.maximum(depth - 2, 0) / 7)**1.5)
        shade = .44 + .56 * np.exp(-depth / 112)
        color = (glaze + (rim[None, :, :] - glaze) * lip) * shade
    elif mouth.opening:
        lip = np.exp(-depth * 45)
        shade = .14 + .86 * np.exp(-depth * (3.5 + .9 * (bottom - top) / mouth.opening))
        color = (glaze + (rim[None, :, :] - glaze) * lip) * shade
    else:
        color = np.broadcast_to(glaze, (size, width, 3)).copy()
    rng = np.random.default_rng(mouth.left)
    grain = gaussian_filter(rng.normal(0, 1, (size, width)), (.85, .85))
    color += grain[:, :, None] * (2.2 if mouth.opening else 5)
    image = np.clip(np.rint(color), 0, 255).astype(np.uint8)
    return Image.fromarray(np.concatenate([image, image[:, 1:width // 2 + 4]], axis=1))


def _texture_charts(mesh, surface, spec, mouth, atlas, size, gutter, mouth_start):
    from .catalog_handles import polygon_mask

    left, top, right, bottom = surface.projection['sourceBounds']
    width = right - left
    scale = (bottom - top) / DISPLAY_HEIGHT
    x, y, z = mesh.vertices.T
    px = x * scale + (left + right) / 2
    py = bottom - y * scale
    row_left, row_right = _row_extents(surface, spec)
    rows = np.arange(top, bottom + 1)
    if mouth and mouth.profile:
        rows, centers, radii = mouth_sections(surface, mouth)
        row_left, row_right = centers - radii - left, centers + radii - left
    elif mouth:
        rim_left, rim_right = calibrated_rim(rows, row_left + left, row_right + left, top, mouth)
        row_left, row_right = rim_left - left, rim_right - left
    center = np.interp(py, rows, (row_left + row_right) / 2) + left
    body = apply_photo_texture(mesh, atlas, center_x=(center - (left + right) / 2) / scale)

    face_x, face_y, face_z = np.column_stack([px, py, z * scale])[mesh.faces].mean(axis=1).T
    ix = np.clip(np.rint(face_x - left).astype(int), 0, width)
    iy = np.clip(np.rint(face_y - top).astype(int), 0, bottom - top)
    attachment = np.zeros(len(mesh.faces), dtype=bool)
    for handle in spec['handles'] if spec else ():
        footprint = polygon_mask(handle.outline, surface.mask.shape, left, top)
        ys, depth = np.asarray(handle.depth).T
        mid = np.interp(face_y, ys, depth)
        distance = np.abs((np.abs(face_z) if handle.mirrored else face_z) - mid)
        attachment |= footprint[iy, ix] & (distance <= handle.thickness + 2)

    # Duplicate only the vertices whose faces move to a different chart.
    faces = body.faces.copy()
    uv = body.visual.uv.copy()
    uv[:, 0] = (uv[:, 0] * (size - 1) + .5) / atlas.width
    uv[:, 1] = (uv[:, 1] * (atlas.height - 1) + .5) / atlas.height
    indices, inverse = np.unique(mesh.faces[attachment], return_inverse=True)
    faces[attachment] = len(body.vertices) + inverse.reshape(-1, 3)
    u = np.clip((px[indices] - left) / width, 0, 1)
    v = np.clip(y[indices] / DISPLAY_HEIGHT, 0, 1)
    direct = np.column_stack([
        (size + gutter + .5 + u * (size // 2 - 1)) / atlas.width,
        (.5 + v * (atlas.height - 1)) / atlas.height,
    ])
    normals = mesh.vertex_normals
    vertices = [body.vertices, mesh.vertices[indices]]
    chart_uvs = [uv, direct]
    chart_normals = [body.vertex_normals, normals[indices]]

    if mouth:
        face_center = np.interp(face_y, rows, (row_left + row_right) / 2) + left
        radial_x = face_x - face_center
        radial = np.hypot(radial_x, face_z)
        normal = mesh.face_normals
        outward = (normal[:, 0] * radial_x + normal[:, 2] * face_z) / np.maximum(radial, .01)
        exterior_radius = np.interp(face_y, rows, (row_right - row_left) / 2)
        floor = interior_floor(top, bottom, mouth)
        rim = (face_y < top + max(2.7, scale * .16)) & (normal[:, 1] > .45)
        inner_radius = interior_radius(np.maximum(face_y - top, 0), exterior_radius, mouth)
        inner_wall = (face_y <= floor + 3) & (radial < exterior_radius + 3) & (outward < -.06)
        inner_base = (np.abs(face_y - floor) <= scale * .43) & (normal[:, 1] > .32) & (
            radial < inner_radius + scale * .18
        )
        select = (rim | ((inner_wall | inner_base) if mouth.opening else False)) & ~attachment
        inner_vertices, reverse = np.unique(body.faces[select], return_inverse=True)
        faces[select] = len(body.vertices) + len(indices) + reverse.reshape(-1, 3)
        strip_u = body.visual.uv[inner_vertices, 0]
        strip_v = np.clip((body.vertices[inner_vertices, 1] * scale - (bottom - floor))
                          / (floor - top), 0, 1)
        chart_uvs.append(np.column_stack([
            (mouth_start + .5 + strip_u * (size // 3 - 1)) / atlas.width,
            (.5 + strip_v * (size - 1)) / atlas.height,
        ]))
        vertices.append(body.vertices[inner_vertices])
        chart_normals.append(body.vertex_normals[inner_vertices])

    textured = trimesh.Trimesh(vertices=np.vstack(vertices), faces=faces, process=False)
    textured.remove_unreferenced_vertices()
    # UV splits retain smooth ceramic normals even where the texture chart changes.
    used = np.unique(faces)
    textured.vertex_normals = np.vstack(chart_normals)[used]
    return attach_photo_texture(textured, atlas, np.vstack(chart_uvs)[used])
