"""Reconstruct the observed silhouette and project the original photograph onto it."""
import io

import numpy as np
import trimesh
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from skimage.measure import marching_cubes

from .config import DISPLAY_HEIGHT
from .mouth_cavity import inspect_mouth
from .photo_surface import attach_wrapped_photo_texture, balance_glaze, glaze_cavity, inspect_glaze, photo_surface, segment_photo
from .quality import section_width_profile


class FrontSurface:
    def __init__(self, image, mask=None):
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1024, 1536))
        mask = segment_photo(image, keep_openings=True) if mask is None else np.asarray(mask, dtype=bool)
        rows, columns = np.where(mask)
        if not len(rows) or np.ptp(rows) < 20 or np.ptp(columns) < 10:
            raise ValueError("无法提取完整的器物轮廓，请上传器物完整入镜的正面照片。")
        left, right = int(columns.min()), int(columns.max())
        top, bottom = int(rows.min()), int(rows.max())
        self.mask = mask[top:bottom + 1, left:right + 1]
        self.width = (right - left) * DISPLAY_HEIGHT / (bottom - top)
        self.projection = {
            "version": 5,
            "geometry": "front-silhouette",
            "coverage": "symmetric-full",
            "method": "正面照片轮廓与直接纹饰投影，厚度估计",
            "sourceBounds": [left, top, right, bottom],
        }
        crop = np.asarray(image)[top:bottom + 1, left:right + 1]
        distance = distance_transform_edt(np.pad(self.mask, 1))[1:-1, 1:-1]
        inset = max(2, round(self.mask.shape[1] * .015))
        safe = np.zeros_like(self.mask)
        self._open_rows = np.zeros(self.mask.shape[0])
        for row, (foreground, clearance) in enumerate(zip(self.mask, distance)):
            boundaries = np.flatnonzero(np.diff(np.r_[False, foreground, False]))
            self._open_rows[row] = len(boundaries) > 2
            for left, right in boundaries.reshape(-1, 2):
                stroke = clearance[left:right]
                # A thin ear or rim still contributes clean center pixels.
                safe[row, left:right] = stroke >= min(inset, max(1, .75 * stroke.max()))
        self._open_rows = gaussian_filter1d(self._open_rows, 2)
        glaze = inspect_glaze(crop, self.mask)
        self.glaze = {'lowTexture': glaze['lowTexture'], 'sideShadow': glaze['sideShadow'],
                      'overheadOpening': bool(glaze['opening'].any())}
        self.neutral_glaze = self.glaze['sideShadow'] or self.glaze['overheadOpening']
        if self.neutral_glaze and safe.any():
            crop, safe = balance_glaze(crop, self.mask, safe, glaze)
        indices = distance_transform_edt(~safe, return_distances=False, return_indices=True)
        colors = (crop[tuple(indices)] if safe.any() else crop).round().astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(colors).save(buffer, format="JPEG", quality=95, subsampling=0)
        self.atlas = Image.open(io.BytesIO(buffer.getvalue()))

    def build_mesh(self):
        mask = Image.fromarray(self.mask)
        mask.thumbnail((240, 240), Image.Resampling.NEAREST)
        silhouette = np.asarray(mask)
        width, height = mask.size
        padded = np.pad(silhouette, 2)
        distance = (distance_transform_edt(padded) - distance_transform_edt(~padded)).astype(np.float32)
        columns = np.arange(width + 4)[None, :]
        left = np.where(padded, columns, width + 4).min(axis=1)
        right = np.where(padded, columns, -1).max(axis=1)
        radius = np.maximum((right - left) / 2, 1)
        middle = (left + right) / 2
        section_depth = gaussian_filter1d(radius, 2) * .84
        lateral = (columns - middle[:, None]) / radius[:, None]
        dome = section_depth[:, None] * np.sqrt(np.maximum(1 - lateral**2, 0))
        # Taper toward the silhouette boundary, including through visible openings.
        envelope = np.minimum(
            np.maximum(dome, 1.25),
            1.25 * np.sqrt(np.maximum(distance, 0) * section_depth[:, None]),
        ).astype(np.float32)
        extent = int(np.ceil(envelope.max())) + 1
        depth = np.abs(np.arange(-extent, extent + 1, dtype=np.float32))
        volume = np.minimum(distance[:, :, None], envelope[:, :, None] - depth)
        vertices, faces, _, _ = marching_cubes(volume, level=.12, allow_degenerate=False)
        yy, xx, zz = vertices.T
        points = np.column_stack([
            ((xx - 1.5) / width - .5) * self.width,
            (yy.max() - yy) * DISPLAY_HEIGHT / np.ptp(yy),
            (zz - extent) * DISPLAY_HEIGHT / height,
        ])
        mesh = trimesh.Trimesh(vertices=points, faces=faces, process=True)
        mesh.fix_normals()
        return mesh

    def texture(self, mesh):
        _, atlas, _ = photo_surface(self.atlas, self.mask, size=1024, neutral_glaze=self.neutral_glaze)
        x, y, z = mesh.vertices.T
        height = np.clip((y - y.min()) / np.ptp(y), 0, 1)
        count, columns = self.mask.shape
        rows = (1 - height) * (count - 1)
        left = self.mask.argmax(axis=1)
        right = columns - 1 - self.mask[:, ::-1].argmax(axis=1)
        center = np.interp(rows, np.arange(count), (left + right) / 2)
        width = np.interp(rows, np.arange(count), (right - left) / 2)
        lateral = (x * (columns - 1) / self.width + (columns - 1) / 2 - center) / np.maximum(width, 1)
        depth_profile = section_width_profile(mesh.vertices, 2)
        depth = np.ptp(z) if depth_profile is None else np.interp(height, *depth_profile)
        away = (z - (z.max() + z.min()) / 2) / np.maximum(depth / 2, .05)
        angular = np.arctan2(lateral, away)
        angular = np.where((away < 0) & (angular < 0), angular + 2 * np.pi, angular)
        planar = np.arcsin(np.clip(lateral, -1, 1))
        planar = np.where(away < 0, np.pi - planar, planar)
        ears = np.interp(rows, np.arange(count), self._open_rows) * np.clip((np.abs(lateral) - .25) / .45, 0, 1)
        u = np.mod((angular + (planar - angular) * ears) / (2 * np.pi), 1)
        return attach_wrapped_photo_texture(mesh, atlas, u)

    def texture_scene(self, mesh, diagnosis):
        """Keep the photo projection on the exterior when the source has a confirmed cavity."""
        mouth = inspect_mouth(mesh, diagnosis)
        exterior_and_cavity = trimesh.Scene(self.texture(mesh))
        if mouth is not None and mouth.state == 'open':
            return glaze_cavity(exterior_and_cavity, mouth)
        return exterior_and_cavity

    def align_mesh(self, mesh):
        """Fit horizontal cross-sections to the photo while retaining the mesh's depth."""
        vertices = np.asarray(mesh.vertices)
        low, high = vertices[mesh.edges_unique].transpose(1, 0, 2)
        dy = high[:, 1] - low[:, 1]
        levels = np.linspace(.15, DISPLAY_HEIGHT - .15, 96)
        source = np.full((len(levels), 2), np.nan)
        for i, y in enumerate(levels):
            cuts = (np.minimum(low[:, 1], high[:, 1]) < y) & (y < np.maximum(low[:, 1], high[:, 1]))
            if cuts.any():
                x = low[cuts, 0] + (y - low[cuts, 1]) / dy[cuts] * (high[cuts, 0] - low[cuts, 0])
                source[i] = [x.min(), x.max()]

        if np.isfinite(source[:, 0]).sum() < len(levels) * .85:
            return None

        height, width = self.mask.shape
        target = np.full_like(source, np.nan)
        rows = np.rint((1 - levels / DISPLAY_HEIGHT) * (height - 1)).astype(int)
        for i, row in enumerate(rows):
            columns = np.flatnonzero(self.mask[row])
            if columns.size:
                target[i] = (columns[[0, -1]] / (width - 1) - .5) * self.width
        if np.isfinite(target[:, 0]).sum() < len(levels) * .85:
            return None

        def interpolate(bounds):
            valid = np.isfinite(bounds[:, 0])
            filled = np.column_stack([
                np.interp(levels, levels[valid], edge[valid]) for edge in bounds.T
            ])
            smooth = gaussian_filter1d(filled, 1.0, axis=0)
            return np.column_stack([np.interp(vertices[:, 1], levels, edge) for edge in smooth.T])

        source_left, source_right = interpolate(source).T
        target_left, target_right = interpolate(target).T
        scale = np.clip(
            (target_right - target_left) / np.maximum(source_right - source_left, .05), .55, 2,
        )
        center_offset = (target_left + target_right - source_left - source_right) / 2
        displacement = (vertices[:, 0] - (source_left + source_right) / 2) * (scale - 1) + center_offset
        aligned = mesh.copy()
        aligned.vertices[:, 0] += displacement
        return aligned
