"""Mouth landmarks and estimated interior geometry for the photographed vessels."""
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .config import DISPLAY_HEIGHT


@dataclass(frozen=True)
class RimProfile:
    # Depth below the lip crest and radius, in resized photo pixels.
    outer: tuple[tuple[float, float], ...]
    inner: tuple[tuple[float, float], ...]
    # Depth below the crest and corresponding row on the front of the vessel.
    front: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Mouth:
    left: int
    right: int
    front_row: int
    opening: int = 0
    wall: int = 8
    inner_row: int | None = None
    profile: RimProfile | None = None


# Outer rim edges, exterior sampling row at the lip, opening diameter, and
# estimated body wall thickness, in the resized catalog photo's pixel units.
CATALOG_MOUTHS = {
    'cma-94820': Mouth(283, 532, 153, 215, 10),
    'cma-111799': Mouth(270, 529, 180, 223, 12),
    'cma-119577': Mouth(304, 631, 161, 272, 13),
    'cma-125996': Mouth(260, 660, 154, 350, 12),
    'cma-284746': Mouth(308, 409, 116, 80, 8),
    'cma-119681': Mouth(293, 398, 157, 83, 9),
    'cma-134979': Mouth(260, 400, 108, 116, 8),
    'cma-153286': Mouth(305, 373, 137),  # The photo shows the lid in place.
    'cma-311692': Mouth(304, 427, 201, 99, 8),
    'cma-149955': Mouth(242, 422, 108, 144, 11),
    'cma-137198': Mouth(329, 577, 152, 220, 11),
    'cma-140187': Mouth(248, 444, 167, 162, 8, inner_row=156),
    'cma-122443': Mouth(231, 348, 96, 96, 8),
    'cma-140168': Mouth(290, 413, 146, 102, 8),
    'cma-76524': Mouth(311, 589, 297, 246, 11, inner_row=254, profile=RimProfile(
        outer=((0, 131), (1, 135), (4, 138), (9, 139), (17, 140), (23, 143),
               (31, 155), (42, 177), (55, 199), (72, 221), (92, 236), (112, 245)),
        inner=((0, 131), (1, 127.5), (4, 124), (8, 123), (14, 123.5),
               (21, 126), (30, 137), (42, 160), (55, 184), (72, 208)),
        front=((0, 297), (8, 302), (18, 311), (30, 321),
               (48, 334), (72, 353), (94, 370)),
    )),
    'cma-94798': Mouth(241, 357, 111, 98, 8),
    'cma-154732': Mouth(235, 390, 122, 128, 9),
    'cma-84460': Mouth(256, 442, 207, 160, 8, inner_row=197),
    'cma-93946': Mouth(218, 461, 139, 211, 8, inner_row=132),
    'cma-94847': Mouth(292, 382, 166, 72, 9),
}


def exterior_source_rows(rows, top, mouth):
    """Move past the photographed opening to sample the front of the rim."""
    shift = max(0, mouth.front_row - top)
    weight = np.clip(1 - (rows - top) / max(28, 3.5 * shift), 0, 1)
    sampled = rows + shift * weight**2 * (3 - 2 * weight)
    if mouth.profile:
        depths, photo_rows = np.asarray(mouth.profile.front).T
        sampled = blend_rim_profile(rows - top, sampled, depths, photo_rows)
    return sampled


def blend_rim_profile(depth, original, stations, values):
    """Follow the measured section before merging back into the photo-derived body."""
    weight = np.clip((stations[-1] - depth) / (stations[-1] - stations[-2]), 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    measured = PchipInterpolator(stations, values)(np.clip(depth, 0, stations[-1]))
    return original + (measured - original) * weight


def calibrated_rim(rows, left, right, top, mouth):
    """Keep the photographed width at the lip and blend into the neck."""
    sampled = exterior_source_rows(rows, top, mouth)
    left = np.interp(sampled, rows, left)
    right = np.interp(sampled, rows, right)
    span = max(8, (mouth.right - mouth.left) * .065)
    weight = np.clip(1 - (rows - top) / span, 0, 1)
    weight = weight**2 * (3 - 2 * weight)
    return left + (mouth.left - left) * weight, right + (mouth.right - right) * weight


def interior_radius(depth, outer_radius, mouth):
    """Estimate the wall from the lip measurement and taper it into the body."""
    if not mouth.opening:
        return np.zeros_like(outer_radius)
    lip_wall = (mouth.right - mouth.left - mouth.opening) / 2
    blend = np.exp(-depth / max(lip_wall, 6))
    thickness = mouth.wall + (lip_wall - mouth.wall) * blend
    radius = np.maximum(outer_radius - thickness, outer_radius * .45)
    if mouth.profile:
        depths, measured = np.asarray(mouth.profile.inner).T
        radius = blend_rim_profile(depth, radius, depths, measured)
    return radius


def interior_floor(top, bottom, mouth):
    return bottom - max(2 * mouth.wall, .047 * (bottom - top))


def mouth_sections(surface, mouth):
    """Trace the photographed exterior for vessels without local attachments."""
    left, top, _, bottom = surface.projection['sourceBounds']
    photo_rows = np.flatnonzero(surface.mask.any(axis=1))
    edges = np.array([np.flatnonzero(surface.mask[row])[[0, -1]] + left for row in photo_rows])
    rows = np.linspace(top, bottom, 161)
    outer_left, outer_right = (
        gaussian_filter1d(np.interp(rows, photo_rows + top, edge), .9)
        for edge in edges.T
    )
    outer_left, outer_right = calibrated_rim(rows, outer_left, outer_right, top, mouth)
    centers = (outer_left + outer_right) / 2
    radius = (outer_right - outer_left) / 2
    if mouth.profile:
        depths, measured = np.asarray(mouth.profile.outer).T
        detailed_rows = np.r_[top + np.arange(25), rows[rows > top + 25]]
        depth = detailed_rows - top
        radius = blend_rim_profile(depth, np.interp(detailed_rows, rows, radius), depths, measured)
        centers = np.interp(detailed_rows, rows, centers)
        lip_center = (mouth.left + mouth.right) / 2
        weight = np.clip((52 - depth) / 28, 0, 1)
        centers += (lip_center - centers) * weight**2 * (3 - 2 * weight)
        rows = detailed_rows
    return rows, centers, radius


def build_catalog_vessel(surface, mouth):
    """Revolve the outer wall, continuous lip, inner wall and vessel floor."""
    left, top, right, bottom = surface.projection['sourceBounds']
    rows, centers, outer = mouth_sections(surface, mouth)
    floor = interior_floor(top, bottom, mouth)
    floor_radius = np.interp(floor, rows, outer)
    outer_path = np.column_stack([outer[::-1], bottom - rows[::-1]])
    if mouth.opening:
        inner_rows = np.r_[rows[rows < floor], floor]
        thickness = interior_radius(inner_rows - top, np.r_[outer[rows < floor], floor_radius], mouth)
        inner_path = np.column_stack([thickness, bottom - inner_rows])
        if mouth.profile:
            # The rounded inner and outer paths share the crest.
            inner_path = inner_path[1:]
        section = np.vstack([[0, 0], outer_path, inner_path, [0, bottom - floor]])
    else:
        section = np.vstack([[0, 0], outer_path, [0, bottom - top]])
    mesh = trimesh.creation.revolve(section, sections=128)
    old_x, old_y, old_z = mesh.vertices.T.copy()
    offset = np.interp(bottom - old_z, rows, centers) - (left + right) / 2
    mesh.vertices = np.column_stack([old_x + offset, old_z, -old_y]) * (DISPLAY_HEIGHT / (bottom - top))
    mesh.fix_normals()
    return mesh
