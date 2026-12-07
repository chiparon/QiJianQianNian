"""Regression tests for photo-only color correction and bounded round-vessel edits."""
import unittest

import numpy as np
import trimesh
from PIL import Image

from app.front_surface import FrontSurface
from app.interactive_refine import regularize_round_vessel
from app.mouth_cavity import geometry_parts, welded_geometry
from app.photo_surface import photo_surface, profile_mesh
from app.quality import eligible_round_vessel, remove_dangling_triangles, round_vessel_metrics, round_vessel_sections
from app.vision_diagnose import record_glaze_evidence


def glaze_photo(painted=False):
    y, x = np.indices((184, 164))
    mask = ((x - 82) / 73)**2 + ((y - 93) / 84)**2 <= 1
    light = 225 - .7 * x + 2.4 * np.sin(x * .7) * np.sin(y * .2)
    band = x > 82 + 66 * np.sqrt(np.clip(1 - ((y - 93) / 84)**2, 0, 1))
    light[band] *= .32
    rgb = np.stack((light, light - 2, light - 5), axis=-1)
    if painted:
        rgb[mask & ((x // 9 + y // 12) % 2 == 1)] = [76, 90, 181]
    rgb[~mask] = 18
    return Image.fromarray(rgb.clip(0, 255).astype('uint8')), mask


def round_pot():
    levels = np.linspace(.6, 29.95, 78)
    radius = np.interp(levels, [0, 3, 11, 17, 22, 26, 29.95], [6, 7, 10, 11, 10, 6, 4])
    vertices = profile_mesh([[0, 0], *zip(radius, levels), [0, 30]], segments=96)
    vertices.merge_vertices()
    vertices.update_faces(vertices.nondegenerate_faces())
    vertices.remove_unreferenced_vertices()
    vertices.fix_normals()
    xyz = vertices.vertices
    theta = np.arctan2(xyz[:, 2], xyz[:, 0])
    dent = np.exp(-((xyz[:, 1] - 24.3) / 2.0)**2) * (.9 * np.sin(theta)**8)
    xyz[:, [0, 2]] *= 1 - .38 * dent[:, None]
    xyz[:, 0] += .55 * np.exp(-((xyz[:, 1] - 24.6) / 2.2)**2)
    return vertices


class RoundGlazeTest(unittest.TestCase):
    def test_shadowed_glaze_side_recovers_without_erasing_fine_contrast(self):
        image, mask = glaze_photo()
        surface = FrontSurface(image, mask)
        self.assertTrue(surface.glaze['sideShadow'])
        _, original, _ = photo_surface(image, mask, 384)
        _, corrected, _ = photo_surface(surface.atlas, surface.mask, 384, neutral_glaze=True)
        measure = lambda im: np.asarray(im)[98:282, 82:111].mean()
        self.assertGreater(measure(corrected), measure(original) + 35)
        self.assertGreater(np.quantile(np.asarray(corrected)[120:260, 85:110, 0], .05), 148)
        self.assertGreater(np.std(np.asarray(corrected)[126:137, :38, 0]), 1.)

    def test_saturated_paint_leaves_color_correction_disabled(self):
        image, mask = glaze_photo(painted=True)
        surface = FrontSurface(image, mask)
        self.assertFalse(surface.glaze['lowTexture'])
        self.assertFalse(surface.neutral_glaze)
        pixels = np.asarray(surface.atlas)
        blue = pixels[(pixels[:, :, 2].astype(float) - pixels[:, :, 0]) > 80]
        np.testing.assert_allclose(np.median(blue, axis=0), [76, 90, 181], atol=5)

    def test_dented_round_pot_is_regulated_with_foot_and_topology_preserved(self):
        image, mask = glaze_photo()
        surface = FrontSurface(image, mask)
        mesh = round_pot()
        sections, before = eligible_round_vessel(mesh, surface, {})
        corrected = regularize_round_vessel(trimesh.Scene(mesh), sections)
        edited, = geometry_parts(corrected)
        self.assertTrue(welded_geometry([edited]).is_watertight)
        np.testing.assert_array_equal(edited.vertices[mesh.vertices[:, 1] < 1.5], mesh.vertices[mesh.vertices[:, 1] < 1.5])
        after = round_vessel_metrics(round_vessel_sections(edited))
        self.assertLess(after['shoulderRoundError'], before['shoulderRoundError'] * .80)

    def test_flat_and_handled_forms_reject_automatic_rounding(self):
        image, mask = glaze_photo()
        surface, mesh = FrontSurface(image, mask), round_pot()
        for diagnosis in ({'flatProfile': True}, {'sideEvidence': {'ratio': .46}}, {'depthRatio': .7},
                          {'attachments': ['双耳']}, {'type': '双蝠衔枝耳瓶'}, {'type': '青花抱月瓶'}, {'type': '执壶'}):
            self.assertIsNone(eligible_round_vessel(mesh, surface, diagnosis))
        aperture = mask.copy()
        aperture[83:100, 32:45] = False
        self.assertIsNone(eligible_round_vessel(mesh, FrontSurface(image, aperture), {}))

    def test_photo_opening_does_not_override_lid(self):
        glaze = {'lowTexture': True, 'sideShadow': True, 'overheadOpening': True}
        diagnostic = {'mouthMode': 'covered'}
        record_glaze_evidence(diagnostic, glaze)
        self.assertEqual(diagnostic['glazeEvidence'], glaze)
        self.assertNotEqual(diagnostic.get('mouthObservation'), 'open')

    def test_removes_only_small_three_face_edge_flaps(self):
        vessel = round_pot()
        a, b = vessel.edges_unique[len(vessel.edges_unique) // 2]
        mid = (vessel.vertices[a] + vessel.vertices[b]) / 2 + [.001, 0, .003]
        noisy = trimesh.Trimesh(vertices=np.vstack([vessel.vertices, mid]),
                               faces=np.vstack([vessel.faces, [a, b, len(vessel.vertices)]]), process=False)
        self.assertFalse(noisy.is_watertight)
        repaired = remove_dangling_triangles(noisy)
        self.assertTrue(repaired.is_watertight)
        np.testing.assert_array_equal(repaired.faces, vessel.faces)
        np.testing.assert_array_equal(repaired.vertices, vessel.vertices)
        hole = vessel.copy()
        hole.update_faces(np.arange(2, len(hole.faces)))
        self.assertIs(remove_dangling_triangles(hole), hole)
