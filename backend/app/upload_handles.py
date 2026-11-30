"""Use the photographed gaps to separate fast-mode handles from the vessel wall."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import DISPLAY_HEIGHT


@dataclass(frozen=True)
class HandleBand:
    # Each row gives the estimated body edges in the cropped source photo.
    bounds: np.ndarray
    weight: np.ndarray
    thickness: float

    def at_height(self, y):
        rows = np.arange(len(self.weight))
        source = (1 - y / DISPLAY_HEIGHT) * rows[-1]
        left, right = [np.interp(source, rows, edge) for edge in self.bounds.T]
        weight = np.interp(source, rows, self.weight)
        return left, right, weight


def photographed_handle_band(surface, holes, lip):
    """Require opposite holes at a shared height before removing side copies."""
    height, width = surface.mask.shape
    rows = np.arange(height)
    center = (lip.center / surface.width + .5) * (width - 1)
    left = np.full(height, -1.)
    right = np.full(height, width, dtype=float)
    for y, x in holes:
        if x.mean() < center:
            np.maximum.at(left, y, x)
        else:
            np.minimum.at(right, y, x)
    shared = (left >= 0) & (right < width) & (right > left)
    observed = rows[shared]
    if len(observed) < max(5, .014 * height):
        return None

    first, last = observed[[0, -1]]
    start = max(round(.068 * height), first - round(max(.14 * height, 1.9 * len(observed))))
    if start >= first:
        return None
    end = min(height - 1, last + round(max(.14 * height, 2.4 * len(observed))))
    bounds = np.empty((height, 2), dtype=float)
    for row, mask in enumerate(surface.mask):
        columns = np.flatnonzero(mask)
        bounds[row] = columns[[0, -1]] if len(columns) else [center, center]
    # The inner edges of the handle holes trace the neck. Extend that
    # measurement into the adjoining silhouette with a smooth transition.
    radius = .5 * gaussian_filter1d(right[shared] - left[shared], 3)
    midpoint = .5 * gaussian_filter1d(left[shared] + right[shared], 3)
    photo_neck = np.column_stack([midpoint - radius + .8, midpoint + radius - .8])
    interval = np.arange(start, end + 1)
    anchors = np.r_[start, observed, end]
    traced = np.vstack([bounds[start], photo_neck, bounds[end]])
    bounds[interval] = gaussian_filter1d(np.column_stack([
        np.interp(interval, anchors, edge) for edge in traced.T
    ]), max(2, .007 * height), axis=0)
    fade = np.minimum((rows - start) / max(1, (first - start) * .50),
                      (end - rows) / max(1, (end - last) * .66)).clip(0, 1)
    fade = fade**2 * (3 - 2 * fade)
    thickness = np.clip(.28 * len(observed) * DISPLAY_HEIGHT / (height - 1), .50, 1.15)
    return HandleBand(bounds, fade, float(thickness))


def trim_handle_copies(field, band, surface, x, y, z):
    """Keep the central vessel and the photo-backed plane of the two handles."""
    lo, hi, weight = band.at_height(y)
    factor = surface.width / (surface.mask.shape[1] - 1)
    center_x = (lo + hi) * .5 * factor - surface.width / 2
    radius = np.maximum((hi - lo) * .5 * factor, .22)
    valid_rows = weight > 0
    zx = np.abs(z[None, None, :])
    dist = np.hypot(x[None, :, None] - center_x[valid_rows, None, None], zx)
    core = radius[valid_rows, None, None] + .15 - dist
    handles = band.thickness - zx
    shape = np.maximum(core, handles)
    # Blend the correction into the shoulder before extracting the surface.
    original = field[valid_rows]
    field[valid_rows] = original + weight[valid_rows, None, None] * np.minimum(shape - original, 0)
