"""Regression coverage for the belly-only edit and PBR round trip."""
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
import trimesh
from PIL import Image

from app.interactive_refine import refine_scene
from app.quality import porcelain_checks


class AgentGeometryTest(unittest.TestCase):
    def test_local_generation_removes_collapsed_faces_before_texturing(self):
        from app.agent_pipeline import _generate

        closed = trimesh.creation.icosphere(subdivisions=2)
        damaged = trimesh.Trimesh(vertices=closed.vertices, faces=np.vstack([closed.faces, [0, 0, 1]]), process=False)
        surface = Mock()
        surface.build_mesh.return_value = damaged
        surface.texture.side_effect = lambda mesh: mesh
        with patch('app.agent_pipeline._surface', return_value=surface), patch('app.agent_pipeline._trace'):
            result = _generate('test-task', 'v1', 'silhouette', None, {})
        mesh = result.to_geometry()
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(len(mesh.faces), len(closed.faces))

    def test_foot_refine_preserves_clean_curved_and_broad_feet(self):
        heights = np.linspace(0, 30, 301)
        radii = np.interp(heights, [0, .4, 1.2, 3, 12, 23, 30], [5, 6.2, 5.8, 5, 11, 7, 4])
        mesh = trimesh.creation.revolve(np.vstack([[0, 0], np.column_stack([radii, heights]), [0, 30]]),
                                       sections=96, transform=trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        initial = mesh.vertices.copy()
        with self.assertRaisesRegex(ValueError, '已保留原器足'):
            refine_scene(trimesh.Scene(mesh), {'floor': .07})
        np.testing.assert_array_equal(mesh.vertices, initial)

        azimuth = np.arctan2(mesh.vertices[:, 2], mesh.vertices[:, 0])
        localized = (np.abs(azimuth) < .24) & (mesh.vertices[:, 1] < .9)
        mesh.vertices[localized, 0] *= 1.45
        result = refine_scene(trimesh.Scene(mesh), {'floor': .07}).to_geometry()
        np.testing.assert_allclose(result.vertices[:, 1], mesh.vertices[:, 1], atol=1e-8)
        # Normalization can recenter the mesh. Compare displacements to the untouched body.
        stable = mesh.vertices[:, 1] > 3
        shift = (result.vertices[stable] - mesh.vertices[stable]).mean(axis=0)
        movement = result.vertices - mesh.vertices - shift
        self.assertLess(movement[localized, 0].min(), -.5)
        self.assertLess(np.linalg.norm(movement[~localized], axis=1).max(), 1e-8)
        self.assertTrue(result.is_watertight)

    def test_flatten_belly_preserves_round_neck_foot_and_material(self):
        heights = np.linspace(0, 30, 101)
        radii = np.interp(heights, [0, 2, 6, 12, 16, 21, 23, 28, 30], [4, 4, 8, 11, 10, 4, 2.5, 2.5, 3])
        profile = np.vstack([[0, 0], np.column_stack([radii, heights]), [0, 30]])
        mesh = trimesh.creation.revolve(profile, sections=64,
                                       transform=trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        uv = (mesh.vertices[:, [0, 1]] / [22, 30]) + [.5, 0]
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new('RGB', (4, 4), '#457ca0'),
            metallicRoughnessTexture=Image.new('RGB', (4, 4), '#008000'),
            normalTexture=Image.new('RGB', (4, 4), '#8080ff'),
        )
        mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv.copy(), material=material)
        diagnosis = dict(flatProfile=True, depthRatio=.38, axisSymmetric=False, hasReflection=False)
        before = porcelain_checks(mesh, diagnosis)[0]
        refined = refine_scene(trimesh.Scene(mesh), {'depth': .38})
        direct = refined.to_geometry()
        after = porcelain_checks(direct, diagnosis)[0]
        self.assertGreater(before['depthRatio'], .95)
        self.assertAlmostEqual(after['depthRatio'], .38, delta=.065)
        self.assertGreaterEqual(after['neckDepthRatio'], .82)
        self.assertGreaterEqual(after['rimDepthRatio'], .82)
        foot = mesh.vertices[:, 1] < 1.6
        np.testing.assert_allclose(direct.vertices[foot, :2], mesh.vertices[foot, :2], atol=1e-6)
        foot_scale = np.ptp(direct.vertices[foot, 2]) / np.ptp(mesh.vertices[foot, 2])
        self.assertAlmostEqual(foot_scale, .38, places=6)
        belly = (mesh.vertices[:, 1] >= 10) & (mesh.vertices[:, 1] <= 15)
        self.assertAlmostEqual(np.ptp(direct.vertices[belly, 2]) / np.ptp(mesh.vertices[belly, 2]), foot_scale, places=6)
        neck = mesh.vertices[:, 1] >= 23
        self.assertAlmostEqual(np.ptp(direct.vertices[neck, 2]), np.ptp(mesh.vertices[neck, 2]), places=6)
        np.testing.assert_array_equal(direct.faces, mesh.faces)
        np.testing.assert_allclose(direct.visual.uv, uv)
        restored = trimesh.load_scene(io.BytesIO(refined.export(file_type='glb')), file_type='glb', process=False).to_geometry()
        self.assertTrue(restored.is_watertight)
        for attribute in ('baseColorTexture', 'metallicRoughnessTexture', 'normalTexture'):
            np.testing.assert_array_equal(getattr(restored.visual.material, attribute), getattr(material, attribute))
