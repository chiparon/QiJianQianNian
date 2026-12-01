"""重建质量评分的单元测试。

运行：python -m unittest test_quality -v（backend 目录）。
覆盖三类容易出错的地方：指标本身的正确性、缺项时的降级行为、接口鉴权。
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ['QJQN_PRELOAD_MODELS'] = 'false'

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from app import storage
from app.main import app
from app.quality import (
    WEIGHTS, economy_score, evidence_score, quality_report, silhouette_iou,
    structure_score, texture_score,
)
from app.uncertainty import reduce_faces


def upright_cylinder(radius=2.0, height=10.0, sections=96):
    """造一个轴沿 Y 的闭合圆柱，当作「完美重建」的基准件。"""
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return mesh


class ScoreTests(unittest.TestCase):
    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0, places=6)

    def test_closed_mesh_scores_full_structure(self):
        score, detail = structure_score(upright_cylinder())
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertTrue(detail['watertight'])
        self.assertTrue(detail['windingConsistent'])

    def test_open_mesh_loses_half_structure(self):
        mesh = upright_cylinder()
        # 删掉一个面就破水密，结构分应当恰好掉掉水密那一半。
        mesh.update_faces(np.arange(1, len(mesh.faces)))
        score, detail = structure_score(mesh)
        self.assertFalse(detail['watertight'])
        self.assertLessEqual(score, 0.75 + 1e-6)

    def test_empty_mesh_is_zero_not_crash(self):
        empty = trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=int))
        score, detail = structure_score(empty)
        self.assertEqual(score, 0.0)
        self.assertIn('note', detail)

    def test_identical_silhouette_gives_iou_one(self):
        mesh = upright_cylinder()
        # 参照掩膜直接由该网格的包围盒生成，IoU 应当接近 1。
        mask = np.ones((200, 80), dtype=bool)
        iou, detail = silhouette_iou(mesh, mask, width=4.0)
        self.assertGreater(iou, 0.95)
        self.assertEqual(detail['resolution'][1], 256)

    def test_wrong_shape_lowers_iou(self):
        mask = np.ones((200, 80), dtype=bool)
        fat = upright_cylinder(radius=4.0)
        thin = upright_cylinder(radius=2.0)
        wide_iou, _ = silhouette_iou(fat, mask, width=4.0)
        right_iou, _ = silhouette_iou(thin, mask, width=4.0)
        self.assertLess(wide_iou, right_iou)

    def test_missing_mask_is_reported_not_hidden(self):
        report = quality_report(upright_cylinder())
        self.assertEqual(report['items']['silhouette']['score'], 0.0)
        self.assertIn('note', report['items']['silhouette']['detail'])
        self.assertEqual(report['items']['texture']['score'], 0.0)
        self.assertEqual(report['items']['evidence']['score'], 0.0)

    def test_evidence_saturates_at_single_view_baseline(self):
        # 全部顶点都算「直接观测」时应当封顶 1，不会越界。
        score, detail = evidence_score(np.zeros(1000, dtype=np.float32))
        self.assertEqual(score, 1.0)
        self.assertEqual(detail['observedRatio'], 1.0)
        none_score, _ = evidence_score(np.ones(1000, dtype=np.float32))
        self.assertEqual(none_score, 0.0)

    def test_economy_penalises_bloat(self):
        def with_faces(count):
            return trimesh.Trimesh(vertices=np.zeros((3, 3)),
                                   faces=np.zeros((count, 3), dtype=int))
        self.assertEqual(economy_score(with_faces(20_000))[0], 1.0)
        self.assertEqual(economy_score(with_faces(120_000))[0], 1.0)
        self.assertEqual(economy_score(with_faces(600_000))[0], 0.0)
        self.assertLess(economy_score(with_faces(360_000))[0], 1.0)
        self.assertLess(economy_score(with_faces(5_000))[0], 1.0)

    def test_no_uv_is_zero_with_reason(self):
        score, detail = texture_score(upright_cylinder())
        self.assertEqual(score, 0.0)
        self.assertIn('note', detail)

    def test_planar_uv_on_flat_plate_is_uniform(self):
        # 平板正投影贴图没有拉伸，得分应当接近满分。
        plate = trimesh.creation.box(extents=(4, 4, 0.02)).subdivide().subdivide()
        uv = np.asarray(plate.vertices)[:, :2] / 4.0 + 0.5
        plate.visual = trimesh.visual.TextureVisuals(uv=uv)
        score, detail = texture_score(plate)
        self.assertGreater(score, 0.5)
        self.assertIn('wellTexturedArea', detail)

    def test_total_is_weighted_sum(self):
        mesh = upright_cylinder()
        mask = np.ones((200, 80), dtype=bool)
        report = quality_report(mesh, mask=mask, silhouette_width=4.0,
                                uncertainty=np.zeros(len(mesh.vertices), dtype=np.float32))
        expected = sum(report['items'][k]['score'] * WEIGHTS[k] for k in WEIGHTS)
        # 总分由未取整的分量算出，与「取整后再加权」允许 0.1 量级的舍入差。
        self.assertAlmostEqual(report['score'], expected, delta=0.15)
        self.assertTrue(0 <= report['score'] <= 100)
        self.assertIn(report['grade'], {'优', '良', '中', '待改进'})


class ReduceFacesTests(unittest.TestCase):
    def test_small_mesh_untouched(self):
        mesh = upright_cylinder(sections=32)
        self.assertIs(reduce_faces(mesh, ideal=120_000), mesh)

    def test_dense_mesh_reduced_and_still_watertight(self):
        dense = trimesh.creation.icosphere(subdivisions=5)
        self.assertGreater(len(dense.faces), 20_000)
        reduced = reduce_faces(dense, ideal=20_000)
        self.assertLessEqual(len(reduced.faces), len(dense.faces))
        self.assertTrue(reduced.is_watertight)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db_patch = patch('app.storage.DB_PATH',
                              str(Path(self.directory.name) / 'test.sqlite3'))
        self.db_patch.start()
        storage.initialize()
        self.client = TestClient(app)
        self.client.post('/api/auth/register',
                         json={'username': 'quality-tester', 'password': 'test-password'})

    def tearDown(self):
        self.db_patch.stop()
        self.directory.cleanup()

    def test_schema_exposes_weights_and_caveat(self):
        data = self.client.get('/api/quality/schema').json()
        self.assertAlmostEqual(sum(v['weight'] for v in data['labels'].values()), 1.0, places=6)
        self.assertEqual(len(data['keys']), 5)
        self.assertTrue(data['caveat'])

    def test_requires_exactly_one_target(self):
        self.assertEqual(self.client.post('/api/quality', json={}).status_code, 422)
        both = {'taskId': 'a', 'modelUrl': '/files/x/mesh.glb'}
        self.assertEqual(self.client.post('/api/quality', json=both).status_code, 422)

    def test_unknown_task_is_404(self):
        response = self.client.post('/api/quality', json={'taskId': 'does-not-exist'})
        self.assertEqual(response.status_code, 404)

    def test_cannot_read_other_users_task(self):
        with storage.connect() as db:
            db.execute('INSERT INTO reconstructions (id, data, created) VALUES (?, ?, 0)',
                       ('foreign-task', '{"status":"success","owner_id":"someone-else",'
                                        '"quality":{"score":90}}'))
        response = self.client.post('/api/quality', json={'taskId': 'foreign-task'})
        self.assertEqual(response.status_code, 404)

    def test_metrics_degrades_when_no_offline_file(self):
        with patch('app.quality_routes.offline_scores', return_value=None):
            data = self.client.get('/api/quality/metrics').json()
        self.assertFalse(data['available'])
        self.assertIn('quality_eval.py', data['note'])


if __name__ == '__main__':
    unittest.main()