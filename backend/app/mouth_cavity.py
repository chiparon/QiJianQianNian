"""Inspect the upper neck and indent a closed cap while retaining its topology."""

from dataclasses import dataclass
import re

import numpy as np
import trimesh


CAP_EDGE_SPAN = .10


@dataclass(frozen=True)
class MouthProfile:
    state: str
    center: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    rim: float
    floor: float
    height: float

    @property
    def depth_ratio(self):
        return max(0., self.rim - self.floor) / (2 * self.outer.mean())


def covered_mouth(diagnosis):
    diagnosis = diagnosis or {}
    text = ' '.join(str(diagnosis.get(key, '')) for key in ('type', 'category', 'attachments'))
    return 'covered' in (diagnosis.get('mouthMode'), diagnosis.get('mouthObservation')) or bool(re.search(r'有盖|带盖|盖罐|盖瓶|盖钮|带钮|\bcovered\b', text, re.I))


def geometry_parts(scene):
    return [part for part in scene.dump() if isinstance(part, trimesh.Trimesh) and len(part.faces)]


def welded_geometry(parts):
    mesh = trimesh.util.concatenate([
        trimesh.Trimesh(vertices=part.vertices, faces=part.faces, process=False) for part in parts
    ])
    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    return mesh


def _ring_sections(mesh, height):
    section = mesh.section(plane_normal=[0, 1, 0], plane_origin=[0, height, 0])
    if section is None:
        return []
    rings = [loop[:, [0, 2]] for loop in section.discrete if len(loop) >= 5]
    return sorted(rings, key=lambda ring: np.prod(np.ptp(ring, axis=0)), reverse=True)


def _vertical_top(mesh, points, lower):
    triangles = mesh.triangles
    a, b, c = triangles[triangles[:, :, 1].max(axis=1) >= lower].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    determinant = ab[:, 0] * ac[:, 2] - ab[:, 2] * ac[:, 0]
    usable = np.abs(determinant) > 1e-10
    a, ab, ac, determinant = a[usable], ab[usable], ac[usable], determinant[usable]
    heights = []
    for x, z in points:
        dx, dz = x - a[:, 0], z - a[:, 2]
        u = (dx * ac[:, 2] - dz * ac[:, 0]) / determinant
        v = (ab[:, 0] * dz - ab[:, 2] * dx) / determinant
        hits = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        heights.append((a[hits, 1] + u[hits] * ab[hits, 1] + v[hits] * ac[hits, 1]).max(initial=lower))
    return np.asarray(heights)


def inspect_mouth(mesh, diagnosis=None):
    """Confirm hollowness with nested neck rings and height-tested central rays."""
    lo, hi = mesh.bounds
    height = hi[1] - lo[1]
    if height <= 1e-6:
        return None
    is_covered = covered_mouth(diagnosis)
    profile = None
    for fraction in (.018, .031, .048):
        level = hi[1] - height * fraction
        try:
            rings = _ring_sections(mesh, level)
        except (IndexError, ValueError):
            continue
        if not rings:
            continue
        shell = rings[0]
        center = (shell.min(axis=0) + shell.max(axis=0)) / 2
        outer = np.ptp(shell, axis=0) / 2
        if np.min(outer) < height * .022 or np.max(outer) > height * .48:
            continue
        if np.any(np.abs(center - (hi[[0, 2]] + lo[[0, 2]]) / 2) > (hi - lo)[[0, 2]] * .26):
            continue
        offsets = np.array([[0, 0], [.29, 0], [-.29, 0], [0, .29], [0, -.29], [.58, 0], [-.58, 0], [0, .58], [0, -.58]])
        top = _vertical_top(mesh, center + offsets * outer, lo[1])
        crown = float(np.median(top[:5]))
        rim = float(max(level, np.median(top[5:])))
        if is_covered:
            return MouthProfile('covered', center, outer, outer * .78, rim, rim, height)
        for inner_ring in rings[1:]:
            inner = np.ptp(inner_ring, axis=0) / 2
            inner_center = (inner_ring.min(axis=0) + inner_ring.max(axis=0)) / 2
            if (np.all(inner > outer * .26) and np.all(inner < outer * .94)
                    and np.all(np.abs(inner_center - center) < outer * .27)
                    and top[:5].max() < level - height * .012):
                rim_points = center + offsets[5:] / .58 * outer * .92
                rim_height = float(np.median(_vertical_top(mesh, rim_points, level)))
                return MouthProfile('open', inner_center, outer, inner, rim_height, crown, height)
        # A lid knob rises above a broad base. Using the lower slices also catches a narrow knob.
        raised = crown - rim > max(height * .019, outer.min() * .22)
        if raised and hi[1] - level < height * .054:
            return MouthProfile('covered', center, outer, outer * .78, rim, rim, height)
        if profile is None and abs(crown - rim) < height * .015 and np.ptp(top[:5]) < height * .025:
            narrow_neck = np.all(2 * outer < (hi - lo)[[0, 2]] * .79)
            if narrow_neck or (diagnosis or {}).get('mouthMode') == 'open':
                profile = MouthProfile('sealed', center, outer, outer * .77, rim, crown, height)
    if profile is not None:
        for fraction in (.060, .082, .103):
            rings = _ring_sections(mesh, hi[1] - height * fraction)
            if rings and np.all(np.ptp(rings[0], axis=0) > 3.2 * profile.outer):
                return MouthProfile('covered', profile.center, profile.outer, profile.inner, profile.rim, profile.rim, height)
    return profile


def cavity_faces(mesh, mouth):
    """Select faces inside the lip even when the exterior neck narrows below it."""
    if mouth is None or mouth.state != 'open':
        return np.zeros(len(mesh.faces), dtype=bool)
    centers = mesh.triangles_center
    offsets = (centers[:, [0, 2]] - mouth.center) / mouth.outer
    radial = np.linalg.norm(offsets, axis=1)
    normals = mesh.face_normals
    facing_axis = np.sum(normals[:, [0, 2]] * offsets, axis=1) < -.018
    y = centers[:, 1]
    inner_scale = float(np.mean(mouth.inner / mouth.outer))
    lip_distance = np.clip((mouth.rim - y) / max(mouth.rim - mouth.floor, 1e-6), 0., 1.)
    # A recessed floor may face upward, whereas the close outer shoulder faces out.
    return ((y >= mouth.floor - mouth.height * .016) & (y < mouth.rim + mouth.height * .004)
            & (radial < np.minimum(.91, inner_scale + .06 - .11 * lip_distance))
            & (facing_axis | ((normals[:, 1] > .16) & (radial < inner_scale - .025))))


def _radial_clearance(ring, mouth):
    a = (ring[:-1] - mouth.center) / mouth.outer
    b = (ring[1:] - mouth.center) / mouth.outer
    # Containing the axis is essential, even if an adjacent ear encloses a larger projection.
    crossing = (a[:, 1] > 0) != (b[:, 1] > 0)
    p, q = a[crossing], b[crossing]
    if (np.count_nonzero(p[:, 0] - p[:, 1] * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1]) > 0) % 2) == 0:
        return 0.
    edge = b - a
    t = np.clip(-np.sum(a * edge, axis=1) / np.maximum(np.sum(edge**2, axis=1), 1e-12), 0, 1)
    return float(np.linalg.norm(a + t[:, None] * edge, axis=1).min())


def _safe_floor(mesh, mouth, desired):
    start = mouth.rim - mouth.height * .023
    end = max(float(mesh.bounds[0, 1] + mouth.height * .80), desired)
    safe = start
    parameter = np.linspace(0, 1, 33)
    eased = parameter**2 * (3 - 2 * parameter)
    top = float(mesh.bounds[1, 1])
    for height in np.linspace(start, min(start, end), 18):
        rings = _ring_sections(mesh, float(height))
        clearance = max((_radial_clearance(ring, mouth) for ring in rings), default=0.)
        reach = np.interp((top - height) / max(top - end, 1e-6), eased, parameter)
        # At a deeper plane only the inner portion of the eased indentation can cross it.
        if clearance < .85 - .48 * reach:
            break
        safe = float(height)
    return safe + mouth.height * .004


def _subdivide_cap(vertices, faces, region, attributes, mouth):
    """Split long interior edges in both incident faces so the cap stays conforming."""
    for _ in range(4):
        directed = faces[:, [[0, 1], [1, 2], [2, 0]]]
        edges, inverse, counts = np.unique(np.sort(directed, axis=2).reshape(-1, 2), axis=0,
                                           return_inverse=True, return_counts=True)
        active = np.bincount(inverse, weights=np.repeat(region, 3), minlength=len(edges))
        span = np.linalg.norm(np.diff(vertices[edges][:, :, [0, 2]], axis=1)[:, 0] / mouth.outer, axis=1)
        split = (counts == 2) & (active == 2) & (span > CAP_EDGE_SPAN)
        if not split.any():
            break
        midpoints = np.full(len(edges), -1, dtype=int)
        midpoints[split] = np.arange(len(vertices), len(vertices) + split.sum())
        new_edges = edges[split]
        vertices = np.vstack([vertices, vertices[new_edges].mean(axis=1)])
        attributes = [None if attr is None else np.vstack([attr, attr[new_edges].mean(axis=1).astype(attr.dtype)])
                      for attr in attributes]
        assigned = midpoints[inverse].reshape(-1, 3)
        mask = (assigned >= 0) @ np.array([1, 2, 4])
        grouped_faces, grouped_region = [faces[mask == 0]], [region[mask == 0]]
        for pattern in range(1, 8):
            selected = mask == pattern
            if not selected.any():
                continue
            rotation = {1: 0, 2: 1, 4: 2, 3: 0, 6: 1, 5: 2, 7: 0}[pattern]
            a, b, c = np.roll(faces[selected], -rotation, axis=1).T
            ab, bc, ca = np.roll(assigned[selected], -rotation, axis=1).T
            if pattern in (1, 2, 4):
                triangles = [(a, ab, c), (ab, b, c)]
            elif pattern == 7:
                triangles = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            else:
                triangles = [(a, ab, c), (ab, bc, c), (ab, b, bc)]
            grouped_faces.extend(np.column_stack(triangle) for triangle in triangles)
            grouped_region.extend([region[selected]] * len(triangles))
        faces, region = np.vstack(grouped_faces), np.concatenate(grouped_region)
    return vertices, faces, region, attributes


def _indent_part(part, mouth, floor):
    vertices = np.asarray(part.vertices)
    faces = np.asarray(part.faces)
    centers = part.triangles_center
    radius = np.linalg.norm((centers[:, [0, 2]] - mouth.center) / mouth.outer, axis=1)
    level = mouth.rim - mouth.height * .044
    region = (radius < 1.06) & (centers[:, 1] > level) & (part.face_normals[:, 1] > .18)
    if mouth.state == 'open':
        region = cavity_faces(part, mouth) & (part.face_normals[:, 1] > .35)
        level = mouth.floor - mouth.height * .02
    if not region.any():
        return part

    attrs = getattr(part.visual, 'uv', None)
    vertex_colors = part.visual.vertex_colors if part.visual.kind == 'vertex' else None
    if np.any(np.linalg.norm(np.ptp(vertices[faces[region]][:, :, [0, 2]], axis=1) / mouth.outer, axis=1) > CAP_EDGE_SPAN):
        vertices, faces, region, (attrs, vertex_colors) = _subdivide_cap(
            vertices, faces, region, [attrs, vertex_colors], mouth)
    points = vertices.copy()
    radius = np.linalg.norm((points[:, [0, 2]] - mouth.center) / mouth.outer, axis=1)
    selected = np.zeros(len(points), dtype=bool)
    selected[faces[region]] = True
    selected &= points[:, 1] >= level
    transition = np.clip((.77 - radius[selected]) / .48, 0., 1.)
    blend = transition**2 * (3 - 2 * transition)
    points[selected, 1] -= blend * np.maximum(0., points[selected, 1] - floor)
    if not np.any(blend > 0):
        return part
    result = trimesh.Trimesh(vertices=points, faces=faces, vertex_colors=vertex_colors, process=False)
    if attrs is not None:
        result.visual = trimesh.visual.TextureVisuals(uv=attrs, material=part.visual.material)
    return result


def _round_flat_floor(parts, original, mouth, strength):
    """Push a broad shallow disk into a smooth bowl inside the measured outer wall."""
    inner_limit = float(np.min(mouth.inner / mouth.outer))
    tolerance = mouth.height * .011
    radii, areas = [], []
    for part in parts:
        center = part.triangles_center
        radial = np.linalg.norm((center[:, [0, 2]] - mouth.center) / mouth.outer, axis=1)
        flat = (cavity_faces(part, mouth) & (np.abs(center[:, 1] - mouth.floor) < tolerance)
                & (part.face_normals[:, 1] > .88) & (radial < inner_limit * .87))
        radii.extend(radial[flat])
        areas.extend(part.area_faces[flat])
    if not radii or sum(areas) < .24 * np.pi * np.prod(mouth.inner):
        return None
    radius = min(float(np.quantile(radii, .98)) * 1.10, inner_limit * .88)
    if radius < .42 * inner_limit:
        return None
    reach = radius
    desired = min(mouth.height * .21, float(mouth.outer.mean() * (strength + .35)),
                  float(mouth.floor - original.bounds[0, 1] - mouth.height * .54))
    if desired < .035 * mouth.height:
        return None
    # The lattice contains all points that could be displaced this far. Match each radius
    # to an actual section, including the narrowest part of the neck below the old disk.
    upper = mouth.floor + tolerance * 2
    for level in np.linspace(upper - tolerance, upper - desired, 24):
        clearance = max((_radial_clearance(ring, mouth) for ring in _ring_sections(original, level)), default=0.)
        displacement = (upper - level) / desired
        reach = radius * np.sqrt(max(0., 1 - np.sqrt(displacement)))
        if clearance < reach + .075:
            return None

    edited = []
    for part in parts:
        points = part.vertices.copy()
        radial = np.linalg.norm((points[:, [0, 2]] - mouth.center) / mouth.outer, axis=1)
        allowed = np.zeros(len(points), dtype=bool)
        allowed[part.faces[cavity_faces(part, mouth)]] = True
        band = np.clip(1 - (np.abs(points[:, 1] - mouth.floor) - tolerance) / tolerance, 0, 1)
        radial_weight = np.maximum(0, 1 - (radial / radius)**2)
        points[allowed, 1] -= (desired * radial_weight**2 * band)[allowed]
        part.vertices = points
        edited.append(part)
    return edited


def open_mouth(scene, strength, diagnosis=None):
    if covered_mouth(diagnosis):
        raise ValueError('已标记有盖，保留瓶盖和盖钮')
    parts = geometry_parts(scene)
    original = welded_geometry(parts)
    mouth = inspect_mouth(original, diagnosis)
    if mouth is None or mouth.state == 'covered':
        raise ValueError('未确认安全口沿或检测到盖钮，保留原器口')
    if mouth.state == 'open' and strength <= .78:
        raise ValueError('瓶口已经敞开，可选择清理瓶口内部拉丝')
    if not original.is_watertight:
        raise ValueError('原网格未水密，暂缓开腔')
    edited = _round_flat_floor(parts, original, mouth, strength) if mouth.state == 'open' else None
    if edited is None:
        target = mouth.rim - float(2 * mouth.outer.mean() * strength)
        floor = _safe_floor(original, mouth, target)
        if mouth.floor - floor < mouth.height * .014:
            raise ValueError('器颈内部安全空间不足，保留原器口')
        edited = [_indent_part(part, mouth, floor) for part in parts]
    result = welded_geometry(edited)
    verified = inspect_mouth(result, {'mouthMode': 'open'})
    if (not result.is_watertight or not result.is_winding_consistent or verified is None
            or verified.state != 'open' or verified.depth_ratio < .32
            or (mouth.state == 'open' and verified.floor >= mouth.floor - mouth.height * .014)):
        raise ValueError('开腔后未通过深度和水密复核，保留原器口')
    return trimesh.Scene(edited), verified
