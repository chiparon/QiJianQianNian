"""Fit the round portions of a photographed vessel without replacing its mesh."""
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d

from .config import DISPLAY_HEIGHT


def photo_profile(surface):
    mask = surface.mask
    count, width = mask.shape
    valid = np.flatnonzero(mask.any(axis=1))
    edges = np.array([np.flatnonzero(mask[row])[[0, -1]] for row in valid])
    columns = np.column_stack([np.interp(np.arange(count), valid, edge) for edge in edges.T])
    return (columns / (width - 1) - .5) * surface.width


def _section_radii(mesh, levels, angles):
    """Measure the outermost radius even on a section containing inner walls."""
    y = mesh.vertices[:, 1]
    heights = y[mesh.faces]
    low, high = heights.min(axis=1), heights.max(axis=1)
    radii = np.full((len(levels), len(angles)), np.nan)
    centers = np.full((len(levels), 2), np.nan)
    for i, level in enumerate(levels):
        faces = np.flatnonzero((low < level) & (high > level))
        if not len(faces):
            continue
        lines = trimesh.intersections.mesh_plane(
            mesh, [0, 1, 0], [0, level, 0], local_faces=faces, cached_dots=y - level,
        )[:, :, [0, 2]]
        if not len(lines):
            continue
        endpoints = lines.reshape(-1, 2)
        center = (endpoints.max(axis=0) + endpoints.min(axis=0)) / 2
        p = lines[:, 0, :] - center
        s = lines[:, 1, :] - lines[:, 0, :]
        dx, dz = angles.T[:, :, None]
        den = dx * s[:, 1] - dz * s[:, 0]
        parallel = abs(den) < 1e-10
        den[parallel] = 1
        segment = (p[:, 0] * dz - p[:, 1] * dx) / den
        distance = (p[:, 0] * s[:, 1] - p[:, 1] * s[:, 0]) / den
        hits = np.where(~parallel & (segment >= 0) & (segment <= 1) & (distance > 0), distance, 0)
        radius = hits.max(axis=1)
        if np.all(radius > .15):
            radii[i] = radius
            centers[i] = center
    return radii, centers


def round_upload_body(mesh, surface):
    """Round near-circular bands while preserving the footprint of handles and lids."""
    levels = np.linspace(.30, 28.35, 54)
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    angles = np.column_stack([np.sin(theta), np.cos(theta)])
    radii, centers = _section_radii(mesh, levels, angles)
    valid = np.isfinite(centers[:, 0])
    if valid.sum() < .65 * len(levels):
        return mesh

    rows = np.linspace(DISPLAY_HEIGHT, 0, len(surface.mask))
    left, right = np.column_stack([
        np.interp(levels, rows[::-1], edge[::-1]) for edge in photo_profile(surface).T
    ]).T
    photo_radius = (right - left) / 2
    centers = np.column_stack([np.interp(levels, levels[valid], c[valid]) for c in centers.T])
    radii = np.column_stack([np.interp(levels, levels[valid], r[valid]) for r in radii.T])
    quarter = len(angles) // 4
    x_radius = radii[:, [quarter, 3 * quarter]].mean(axis=1)
    z_radius = radii[:, [0, 2 * quarter]].mean(axis=1)
    belly = photo_radius > .68 * photo_radius.max()
    aspect = np.median(z_radius[belly] / np.maximum(x_radius[belly], .1))
    low, median, high = np.percentile(radii[belly], [10, 50, 90], axis=1)
    # Four equally spaced corners can have a unit aspect ratio too.
    corners = 2 * np.abs(np.mean(radii[belly] * np.exp(-4j * theta), axis=1)) / median
    if (not .78 <= aspect <= 1.32 or np.median((high - low) / median) > .24
            or np.median(corners) > .07):
        return mesh

    typical = np.percentile(radii, 42, axis=1)
    goal = np.minimum(photo_radius, typical * 1.05)
    obvious_handle = np.clip((photo_radius / np.maximum(typical, .1) - 1.045) / .085, 0, 1)
    visible_edge = np.clip((abs(angles[:, 0]) - .57) / .31, 0, 1)
    protect = 1 - obvious_handle[:, None] * visible_edge**2
    stable = np.clip((photo_radius / photo_radius.max() - .21) / .20, 0, 1)
    stable *= np.clip((28.35 - levels) / 2.0, 0, 1)
    stable *= np.clip((np.minimum(x_radius, z_radius) / np.maximum(x_radius, z_radius) - .60) / .20, 0, 1)

    scale = (goal[:, None] / radii).clip(.75, 1.19)
    scale = 1 + .83 * stable[:, None] * protect * (scale - 1)
    scale = gaussian_filter1d(gaussian_filter1d(scale, .65, axis=1, mode="wrap"), .8, axis=0)

    v = mesh.vertices.copy()
    y = v[:, 1]
    xz = v[:, [0, 2]]
    center = np.column_stack([np.interp(y, levels, c) for c in centers.T])
    delta = xz - center
    heading = np.mod(np.arctan2(delta[:, 0], delta[:, 1]) * len(theta) / (2 * np.pi), len(theta))
    index = heading.astype(int) % len(theta)
    angle_mix = heading - np.floor(heading)
    height_index = np.interp(y, levels, np.arange(len(levels)))
    lower = height_index.astype(int)
    upper = np.minimum(lower + 1, len(levels) - 1)
    height_mix = height_index - lower
    paired = np.column_stack([scale[lower, index], scale[lower, (index + 1) % len(theta)],
                              scale[upper, index], scale[upper, (index + 1) % len(theta)]])
    low = paired[:, 0] + angle_mix * (paired[:, 1] - paired[:, 0])
    high = paired[:, 2] + angle_mix * (paired[:, 3] - paired[:, 2])
    v[:, [0, 2]] = center + delta * (low + height_mix * (high - low))[:, None]
    result = mesh.copy()
    result.vertices = v
    return result
