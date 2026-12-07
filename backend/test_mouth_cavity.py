"""Regression cases for bottle mouths, lid protection and cavity-only materials."""

import unittest

import numpy as np
import trimesh
from PIL import Image

from app.front_surface import FrontSurface
from app.interactive_refine import plan_instruction, refine_scene
from app.mouth_cavity import cavity_faces, geometry_parts, inspect_mouth, open_mouth, welded_geometry
from app.photo_surface import glaze_cavity
from app.quality import mouth_quality
from app.render_critic import review
from app.vision_diagnose import diagnose


def bottle(*, flat=1., knob=False):
    profile = [[0, 0], [3, 0], [7, 8], [8, 14], [6, 20], [2.25, 24], [2.2, 27], [2.3, 29], [2.3, 30]]
    profile.extend([[.75, 30], [.75, 31.2], [.60, 31.8], [0, 32]] if knob else [[0, 30]])
    mesh = trimesh.creation.revolve(profile, sections=40,
                                   transform=trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    mesh.vertices[:, 2] *= flat
    return mesh


class MouthCavityTests(unittest.TestCase):
    def test_closed_bottle_automatically_indents_without_open_boundary(self):
        mesh = bottle()
        scene = trimesh.Scene(mesh)
        initial = inspect_mouth(mesh, {'mouthMode': 'open'})
        self.assertEqual(initial.state, 'sealed')
        self.assertEqual(mouth_quality(mesh, [mesh], {'mouthMode': 'open'})[2], {'mouth': .75})
        result, opened = open_mouth(scene, .75, {'mouthMode': 'open'})
        edited = welded_geometry(geometry_parts(result))
        self.assertTrue(edited.is_watertight)
        self.assertTrue(edited.is_winding_consistent)
        self.assertGreater(opened.depth_ratio, .55)
        self.assertGreater(opened.floor, 26)
        below_shoulder = mesh.vertices[:, 1] < 24
        np.testing.assert_array_equal(geometry_parts(result)[0].vertices[:len(mesh.vertices)][below_shoulder], mesh.vertices[below_shoulder])

    def test_flat_flask_keeps_an_elliptical_lip_and_stays_inside_neck(self):
        mesh = bottle(flat=.58)
        start = inspect_mouth(mesh)
        result, opened = open_mouth(trimesh.Scene(mesh), .75)
        self.assertTrue(welded_geometry(geometry_parts(result)).is_watertight)
        self.assertAlmostEqual(opened.outer[1] / opened.outer[0], start.outer[1] / start.outer[0], delta=.03)
        self.assertAlmostEqual(opened.inner[1] / opened.inner[0], .58, delta=.10)
        self.assertGreater(opened.floor, 26)
        self.assertTrue(np.all(opened.inner < opened.outer * .88))

    def test_lid_classification_and_knob_block_modification(self):
        for mesh, diagnosis in [(bottle(), {'mouthMode': 'covered'}), (bottle(), {'type': '青釉盖罐'}), (bottle(knob=True), {})]:
            with self.subTest(diagnosis=diagnosis):
                self.assertEqual(inspect_mouth(mesh, diagnosis).state, 'covered')
                self.assertEqual(mouth_quality(mesh, [mesh], diagnosis)[2], {})
                with self.assertRaisesRegex(ValueError, '瓶盖|盖钮'):
                    refine_scene(trimesh.Scene(mesh), {'mouth': .75}, diagnosis=diagnosis)

    def test_cavity_glaze_clears_color_and_preserves_exterior_uv(self):
        cut, mouth = open_mouth(trimesh.Scene(bottle()), .75)
        mesh = geometry_parts(cut)[0]
        uv = mesh.vertices[:, [0, 1]] / [16, 30] + [.5, 0]
        atlas = np.zeros((24, 48, 3), dtype=np.uint8)
        atlas[:, ::2] = [230, 28, 50]
        atlas[:, 1::2] = [20, 190, 105]
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(atlas)))
        original = trimesh.Scene(mesh)
        before, _, actions = mouth_quality(welded_geometry([mesh]), [mesh], {})
        repaired = geometry_parts(glaze_cavity(original, mouth))
        outside, inside = repaired
        self.assertEqual(actions.get('cavity'), 1.)
        self.assertGreater(before['cavitySaturationRatio'], .8)
        self.assertTrue(welded_geometry(repaired).is_watertight)
        mask = ~cavity_faces(mesh, mouth)
        np.testing.assert_array_equal(outside.visual.uv[outside.faces], uv[mesh.faces[mask]])
        np.testing.assert_array_equal(outside.visual.material.baseColorTexture, atlas)
        self.assertTrue((np.ptp(inside.visual.vertex_colors[:, :3], axis=1) < 40).all())
        after = mouth_quality(welded_geometry(repaired), repaired, {})[0]
        self.assertEqual(after['cavitySaturationRatio'], 0.)
        diagnosis = diagnose(None, use_vision=False)
        _, _, grid, *_ = review(trimesh.Scene(repaired), None, diagnosis, 'hunyuan', None,
                                use_vision=False, allow_redraw=False)
        self.assertEqual(grid.info['topView'].size, (384, 384))

    def test_local_photo_projection_assigns_open_cavity_independent_material(self):
        scene, _ = open_mouth(trimesh.Scene(bottle()), .75)
        mesh, = geometry_parts(scene)
        y, x = np.indices((100, 80))
        mask = ((x - 40) / 29)**2 + ((y - 50) / 44)**2 < 1
        surface = FrontSurface(Image.new('RGB', (80, 100), '#9d2a24'), mask)
        parts = geometry_parts(surface.texture_scene(mesh, {'mouthMode': 'open'}))
        self.assertEqual([p.visual.kind for p in parts], ['texture', 'vertex'])
        self.assertTrue(welded_geometry(parts).is_watertight)

    def test_plain_chinese_mouth_commands_and_explicit_protection(self):
        for prompt in ['把瓶口打开', '瓶口没开口', '清理瓶口封堵']:
            self.assertEqual(plan_instruction(prompt, 'auto').actions, {'mouth': .75})
        self.assertEqual(plan_instruction('瓶口挖深一点', 'auto').actions, {'mouth': .95})
        self.assertEqual(plan_instruction('清理瓶口内部拉丝', 'auto').actions, {'cavity': 1.})
        for prompt in ['别动瓶口', '把瓶口打开，有盖别开']:
            with self.assertRaises(ValueError):
                plan_instruction(prompt, 'auto')
