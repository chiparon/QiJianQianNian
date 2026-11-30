"""运行：python -m unittest test_morphology -v（backend 目录）。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ['QJQN_PRELOAD_MODELS']='false'

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from app.main import app
from app.meshroom_engine import _camera_up
from app.morphology import measure_mesh, measure_profile
from app.multiview_routes import _normalize_scene
from app import storage
from app.uncertainty import drop_degenerate_components, normalize_mesh, orient_engine_mesh, orient_upright, straighten_vessel


class MorphologyTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.db_patch=patch('app.storage.DB_PATH',str(Path(self.directory.name)/'test.sqlite3'))
        self.db_patch.start()
        self.client = TestClient(app)
        self.user=self.client.post('/api/auth/register',json={'username':'tester','password':'test-password'}).json()
        self.items=storage.artifacts()

    def tearDown(self):
        self.db_patch.stop()
        self.directory.cleanup()

    @staticmethod
    def cylinder():
        mesh = trimesh.creation.cylinder(radius=2, height=10, sections=64)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        return mesh

    def test_cylinder_known_dimensions(self):
        result = measure_mesh(self.cylinder())
        self.assertAlmostEqual(result['height'], 30)
        self.assertAlmostEqual(result['maxBellyDiameter'], 12, places=4)
        self.assertAlmostEqual(result['mouthDiameter'], 12, places=4)
        self.assertAlmostEqual(result['footDiameter'], 12, places=4)
        self.assertAlmostEqual(result['heightBellyRatio'], 2.5, places=4)
        self.assertAlmostEqual(result['bellyPosition'], .5, places=4)

    def test_scale_and_translation_invariance(self):
        mesh = self.cylinder()
        first = measure_mesh(mesh)
        mesh.apply_scale(7)
        mesh.apply_translation([100, -20, 300])
        second = measure_mesh(mesh)
        for key in ['maxBellyDiameter', 'mouthDiameter', 'footDiameter', 'heightBellyRatio', 'bellyPosition']:
            self.assertAlmostEqual(first[key], second[key], places=5)

    def test_profile_known_shape_and_belly_position(self):
        result = measure_profile([[2, 5], [5, 12], [1, 15]])
        self.assertAlmostEqual(result['maxBellyDiameter'], 30)
        self.assertAlmostEqual(result['mouthDiameter'], 6)
        self.assertAlmostEqual(result['footDiameter'], 12)
        self.assertAlmostEqual(result['bellyPosition'], .7)
        self.assertEqual(result['bellyPositionLabel'], '偏上')

    def test_invalid_geometry(self):
        for profile in [[], [[1, 0], [2, 0]], [[-1, 0], [2, 1]], [[1, 0], [float('nan'), 1]]]:
            with self.assertRaises(ValueError):
                measure_profile(profile)
        with self.assertRaises(ValueError):
            measure_mesh(trimesh.Trimesh())

    def test_z_up_reconstruction_keeps_top_up(self):
        mesh=trimesh.creation.cone(radius=2,height=10,sections=64)
        upright=normalize_mesh(orient_upright(mesh),30)
        measured=measure_mesh(upright)
        self.assertLess(measured['mouthDiameter'],measured['footDiameter'])
        self.assertAlmostEqual(upright.bounds[0,1],0)
        self.assertAlmostEqual(upright.bounds[1,1],30)

    def test_multiview_aligns_wide_mesh_using_camera_axes(self):
        tilt = np.pi / 6
        rotation = trimesh.transformations.rotation_matrix(tilt, [0, 0, 1])[:3, :3]
        camera_file = Path(self.directory.name) / "StructureFromMotion" / "run" / "cameras.sfm"
        camera_file.parent.mkdir(parents=True)
        camera_file.write_text(json.dumps({
            "poses": [{"pose": {"transform": {"rotation": rotation.ravel(order="F").tolist()}}}],
        }), encoding="utf-8")

        up = _camera_up(Path(self.directory.name))
        np.testing.assert_allclose(up, [-np.sin(tilt), np.cos(tilt), 0], atol=1e-8)
        mesh = trimesh.creation.box(extents=[4, 2, 5])
        mesh.apply_transform(trimesh.geometry.align_vectors([0, 1, 0], up))
        upright = _normalize_scene(trimesh.Scene(mesh), up)

        np.testing.assert_allclose(upright.bounds[:, 1], [0, 30], atol=1e-8)
        np.testing.assert_allclose(sorted(upright.extents[[0, 2]]), [60, 75], atol=1e-8)

    def test_engine_comparison_welds_vertices_without_scrambling_faces(self):
        main = trimesh.creation.icosphere(subdivisions=2, radius=2)
        fragment = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
        fragment.apply_translation([8, 0, 0])
        scene_mesh = trimesh.util.concatenate([fragment, main])
        triangles = scene_mesh.triangles
        unwelded = trimesh.Trimesh(
            vertices=triangles.reshape(-1, 3),
            faces=np.arange(triangles.size // 3).reshape(-1, 3),
            process=False,
        )

        cleaned = drop_degenerate_components(unwelded)

        np.testing.assert_allclose(cleaned.bounds, main.bounds)
        self.assertEqual(len(cleaned.faces), len(main.faces))
        self.assertAlmostEqual(cleaned.area, main.area)
        self.assertTrue(cleaned.is_watertight)

    def test_single_image_uses_engine_up_axis_and_levels_small_tilt(self):
        from app.photo_surface import profile_mesh

        profile = [[8 + 3 * np.sin(y / 12), y] for y in np.linspace(0, 30, 128)]
        mesh = profile_mesh(profile, segments=64)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(7), [0, 0, 1]))
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))

        upright = normalize_mesh(straighten_vessel(orient_engine_mesh(mesh, "triposr")))

        np.testing.assert_allclose(upright.bounds[:, 1], [0, 30], atol=1e-8)
        top = upright.vertices[-65:].mean(axis=0)
        bottom = upright.vertices[:65].mean(axis=0)
        self.assertLess(np.linalg.norm((top - bottom)[[0, 2]]), .3)

    def test_historical_compare_and_measure(self):
        response = self.client.post('/api/compare', json={'leftId': self.items[0]['id'], 'rightId': self.items[1]['id']})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(len(result['rows']), 6)
        self.assertEqual(result['leftMeasurement']['source'], 'profile')
        radii, heights = zip(*self.items[0]['shape'])
        expected_ratio = (max(heights) - min(heights)) / (2 * max(radii))
        self.assertAlmostEqual(result['leftMeasurement']['heightBellyRatio'], expected_ratio)
        for side in ['leftMeasurement', 'rightMeasurement']:
            self.assertEqual(result[side]['height'], 30)
        response = self.client.post('/api/measure', json={'artifactId': self.items[2]['id']})
        self.assertEqual(response.status_code, 200)

    def test_glb_scene_transform_and_uploaded_compare(self):
        task_id = '11111111-1111-4111-8111-111111111111'
        storage.save_reconstruction(task_id,{'status':'success'},self.user['id'])
        scene = trimesh.Scene()
        transform = trimesh.transformations.translation_matrix([4, 12, 7])
        scene.add_geometry(self.cylinder(), transform=transform)
        with tempfile.TemporaryDirectory() as directory, patch('app.config.OUTPUT_DIR', directory):
            scene.export(str(Path(directory) / f'{task_id}.glb'))
            url = f'http://localhost:8000/files/{task_id}/mesh.glb'
            result = self.client.post('/api/measure', json={'modelUrl': url})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertAlmostEqual(result.json()['heightBellyRatio'], 2.5, places=4)
            result = self.client.post('/api/compare', json={
                'leftId': 'uploaded', 'leftModelUrl': url, 'rightId': self.items[1]['id']})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()['leftMeasurement']['source'], 'mesh')

    def test_api_invalid_inputs(self):
        for payload in [{}, {'modelUrl': 'file:///etc/passwd'}, {'modelUrl': 'http://localhost/files/../main.py'},
                        {'artifactId': 'unknown'}, {'artifactId': 'song-ruyao', 'modelUrl': 'test'}]:
            result = self.client.post('/api/measure', json=payload)
            self.assertIn(result.status_code, [404, 422])
        result = self.client.post('/api/compare', json={'leftId': 'unknown', 'rightId': 'song-ruyao'})
        self.assertEqual(result.status_code, 404)

    def test_same_artifact_comparison(self):
        result = self.client.post('/api/compare', json={'leftId': self.items[0]['id'], 'rightId': self.items[0]['id']})
        self.assertEqual(result.status_code, 200)
        for row in result.json()['rows']:
            self.assertEqual(row['left'], row['right'])
        self.assertIn('比例相近', result.json()['insight'])


if __name__ == '__main__':
    unittest.main()
