"""Exercise authenticated Agent3D reconstruction, refinement and downstream APIs."""
import os
import math
import json
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import trimesh
import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import config, storage
from app.main import app
from app.interactive_refine import refine_scene
from app.image_purifier import encode_image
from app.providers import ProviderError
from app import hunyuan_cloud_engine, tripo_cloud_engine
from app.render_critic import _render, review
from app.tokenhub_image_engine import _image_url
from app.vision_diagnose import diagnose

SAMPLE = Path(__file__).parent / 'data' / 'images' / 'cma-111799.jpg'


class AgenticApiTest(unittest.TestCase):
    def test_local_pipeline_preserves_sealed_and_repaired_versions_with_top_views(self):
        from test_mouth_cavity import bottle

        scene = trimesh.Scene(bottle(flat=.66))
        front = encode_image(Image.new('RGB', (120, 140), '#315cc0'))
        y, x = np.indices((140, 120))
        foreground = ((x - 60) / 35) ** 2 + ((y - 75) / 53) ** 2 < 1
        with tempfile.TemporaryDirectory(dir=config.OUTPUT_DIR) as folder, \
             patch.object(storage, 'DB_PATH', str(Path(folder) / 'test.sqlite3')), \
             patch.object(config, 'OUTPUT_DIR', folder), \
             patch.dict(os.environ, {'QJQN_OFFLINE_DEMO': '1', 'QJQN_PRELOAD_MODELS': 'false'}), \
             patch('app.image_purifier._segment', return_value=(foreground, 'test', [])), \
             patch('app.agent_pipeline._generate', return_value=scene), TestClient(app) as client:
            client.post('/api/auth/register', json={'username': 'mouth-test', 'password': 'mouth-test-pass'}).raise_for_status()
            response = client.post('/api/reconstruct/agentic', files={'file': ('front.jpg', front, 'image/jpeg')},
                                   data={'engine': 'silhouette', 'mouth': 'open', 'maxRefineRounds': '0'})
            self.assertEqual(response.status_code, 202, response.text)
            result = self.await_task(client, response.json()['taskId'], lambda row: row['status'] != 'processing')
            self.assertEqual(result['status'], 'success', result.get('error'))
            original, repaired = result['versions']
            self.assertEqual(original['assessment']['measurements']['mouthState'], 'sealed')
            self.assertEqual(repaired['assessment']['measurements']['mouthState'], 'open')
            self.assertEqual(repaired['parentId'], original['id'])
            self.assertTrue(repaired['geometry']['report']['watertight'])
            self.assertEqual(result['currentVersion'], repaired['id'])
            for version in (original, repaired):
                rendered = client.get(version['topViewUrl'])
                self.assertEqual(rendered.status_code, 200)
                self.assertEqual(rendered.headers['content-type'], 'image/png')

    def test_optional_side_photo_replaces_preview_estimate_and_calibrates_flat_vessel_only(self):
        heights = np.linspace(0, 30, 101)
        radii = np.interp(heights, [0, 2, 6, 12, 16, 21, 23, 28, 30], [4, 4, 8, 11, 10, 4, 2.5, 2.5, 3])
        profile = np.vstack([[0, 0], np.column_stack([radii, heights]), [0, 30]])
        scene = trimesh.Scene(trimesh.creation.revolve(profile, sections=48,
                              transform=trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])))
        front = encode_image(Image.new('RGB', (200, 240), '#315cc0'))
        flat = encode_image(Image.new('RGB', (200, 240), '#e53030'))
        round_side = encode_image(Image.new('RGB', (200, 240), '#314faa'))

        def foreground(image):
            y, x = np.indices((image.height, image.width))
            width = 27 if image.getpixel((0, 0))[0] > 180 else 67
            body = ((x - 100) / width) ** 2 + ((y - 128) / 88) ** 2 < 1
            neck = (abs(x - 100) < 10) & (y > 24) & (y < 67)
            return body | neck, 'BiRefNet', []

        with tempfile.TemporaryDirectory(dir=config.OUTPUT_DIR) as folder, \
             patch.object(storage, 'DB_PATH', str(Path(folder) / 'test.sqlite3')), \
             patch.object(config, 'OUTPUT_DIR', folder), \
             patch.dict(os.environ, {'QJQN_PRELOAD_MODELS': 'false', 'QJQN_OFFLINE_DEMO': '1'}), \
             patch('app.image_purifier._segment', side_effect=foreground), \
             patch('app.agent_pipeline._generate', side_effect=lambda *args, **kwargs: scene.copy()) as generate, TestClient(app) as client:
            client.post('/api/auth/register', json={'username': 'pair-test', 'password': 'pair-test-pass'}).raise_for_status()
            for photo, was_flat in [(flat, True), (round_side, False)]:
                response = client.post('/api/reconstruct/agentic', files={
                    'file': ('front.jpg', front, 'image/jpeg'), 'side_image': ('side.jpg', photo, 'image/jpeg'),
                }, data={'engine': 'silhouette', 'maxRefineRounds': '0', 'depth_width_ratio_hint': '.69', 'capture_risks': 'glare,reflection'})
                self.assertEqual(response.status_code, 202, response.text)
                task = response.json()['taskId']
                data = self.await_task(client, task, lambda row: row['status'] != 'processing')
                self.assertEqual(data['status'], 'success', data.get('error'))
                pair = data['diagnosis']['sideEvidence']
                self.assertEqual(pair['source'], 'photo-pair', pair)
                self.assertEqual(len(data['diagnosis']['captureRisks']), 2)
                self.assertAlmostEqual(pair['ratio'], .40 if was_flat else 1, delta=.025)
                self.assertEqual(pair['hint'], .69)
                self.assertEqual(client.get(pair['originalUrl']).status_code, 200)
                self.assertEqual(client.get(pair['purifiedUrl']).status_code, 200)
                self.assertEqual(data['currentVersion'], 'v2' if was_flat else 'v1')
                self.assertEqual(len(data['versions']), 2 if was_flat else 1)
                if was_flat:
                    v1, v2 = data['versions']
                    self.assertEqual(v2['source'], 'side-calibrated')
                    self.assertAlmostEqual(v2['sideCalibration']['after'], .40, delta=.04)
                    self.assertTrue(v2['geometry']['report']['watertight'])
                    self.assertAlmostEqual(v1['assessment']['measurements']['neckDepthRatio'],
                                           v2['assessment']['measurements']['neckDepthRatio'], delta=.05)
            missing_photo = client.post('/api/reconstruct/agentic', files={'file': ('front.jpg', front, 'image/jpeg')},
                                        data={'engine': 'silhouette', 'depth_width_ratio_hint': '.69'})
            self.assertEqual(missing_photo.status_code, 422)
            self.assertEqual(generate.call_count, 2)

    def test_visible_mesh_rejects_anomalous_vision_score_and_defects(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=mesh.vertices[:, [0, 1]] / 2 + .5, material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new('RGB', (8, 8), '#528472')))
        scene = trimesh.Scene(mesh)
        diagnosis = diagnose(None, use_vision=False)
        for score in (0, 10):
            with self.subTest(score=score), patch('app.render_critic.vision_completion', return_value={
                'score': score, 'critical': True, 'defects': ['空模'], 'repair': '重新生成',
            }):
                assessment, *_ = review(scene, None, diagnosis, 'external-glb', None, use_vision=True, allow_redraw=True)
            self.assertGreaterEqual(assessment['geometryScore'], 50)
            self.assertEqual(assessment['score'], assessment['geometryScore'])
            self.assertIsNone(assessment['visualScore'])
            self.assertIsNone(assessment['redraw'])
            self.assertNotIn('空模', assessment['defects'])
            self.assertIn('视觉模型返回异常分值', assessment['note'])
        blank = Image.new('RGB', (528, 572), '#f2efe8')
        with patch('app.render_critic._render', return_value=blank), \
             patch('app.render_critic.vision_completion', return_value={'score': 0, 'critical': True}):
            assessment, *_ = review(scene, None, diagnosis, 'external-glb', None, use_vision=True, allow_redraw=False)
        self.assertEqual(assessment['visualScore'], 0)
        self.assertTrue(assessment['critical'])

    def test_external_glb_v1_and_local_fast_visual_opt_in(self):
        mesh = trimesh.creation.revolve([[0, 0], [4, 0], [7, 8], [6, 18], [3, 24], [3, 30], [0, 30]],
                                       transform=trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=(mesh.vertices[:, [0, 1]] / [16, 30] + [.5, 0]),
            material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (4, 4), '#44766b')))
        glb = trimesh.Scene(mesh).export(file_type='glb')
        with tempfile.TemporaryDirectory(dir=config.OUTPUT_DIR) as directory, \
             patch.object(storage, 'DB_PATH', str(Path(directory) / 'test.sqlite3')), \
             patch.object(config, 'OUTPUT_DIR', directory), \
             patch.dict(os.environ, {'QJQN_PRELOAD_MODELS': 'false', 'QJQN_OFFLINE_DEMO': '1',
                                     'QJQN_LOCAL_VISION_URL': 'http://127.0.0.1:11439/v1', 'QJQN_LOCAL_VISION_MODEL': 'local'}), \
             patch('app.render_critic.vision_completion', return_value={'score': 90}) as vision, TestClient(app) as client:
            client.post('/api/auth/register', json={'username': 'glb-import', 'password': 'agent3d-glb-test'}).raise_for_status()
            wrong = client.post('/api/reconstruct/import', files={'model': ('invalid.glb', b'bad', 'application/octet-stream')})
            self.assertEqual(wrong.status_code, 422)
            accepted = client.post('/api/reconstruct/import', files={'model': ('瓷器.glb', glb, 'model/gltf-binary')})
            self.assertEqual(accepted.status_code, 202, accepted.text)
            task_id = accepted.json()['taskId']
            data = self.await_task(client, task_id, lambda status: status['status'] != 'processing')
            self.assertEqual(data['status'], 'success', data)
            self.assertEqual(data['importStats']['sourceFaces'], len(mesh.faces))
            first, = data['versions']
            self.assertEqual(first['source'], 'imported')
            for key in ('modelUrl', 'renderUrl', 'heatmapUrl'):
                self.assertEqual(client.get(first[key]).status_code, 200)
            self.assertEqual(client.post(f'/api/models/{task_id}/refine', json={
                'instruction': '只把肚子压扁到原厚度的85%', 'mode': 'fast', 'visualReview': True,
            }).status_code, 202)
            explicit = self.await_task(client, task_id, lambda status: status['refinement']['status'] != 'processing')
            self.assertEqual(explicit['refinement']['status'], 'success', explicit)
            self.assertEqual(explicit['versions'][-1]['assessment']['basis'], 'geometry-vision')
            self.assertEqual(client.post(f'/api/models/{task_id}/refine', json={
                'instruction': '只压扁腹部，保留瓶颈', 'mode': 'fast', 'baseVersion': 'v2',
            }).status_code, 202)
            default = self.await_task(client, task_id, lambda status: status['refinement']['status'] != 'processing')
            self.assertEqual(default['refinement']['status'], 'success', default)
            self.assertEqual(default['versions'][-1]['assessment']['basis'], 'geometry')
            self.assertIn('跳过本机视觉复评', default['versions'][-1]['assessment']['note'])
            def foreground(image):
                y, x = np.indices((image.height, image.width))
                return ((x / image.width - .5) / .3) ** 2 + ((y / image.height - .5) / .43) ** 2 < 1, 'fixture', []

            with patch('app.image_purifier._segment', side_effect=foreground):
                photo_import = client.post('/api/reconstruct/import', files={
                    'model': ('配照片.glb', glb, 'model/gltf-binary'),
                    'photo': ('photo.jpg', SAMPLE.read_bytes(), 'image/jpeg'),
                }).raise_for_status()
                paired = self.await_task(client, photo_import.json()['taskId'], lambda status: status['status'] != 'processing')
            self.assertEqual(paired['status'], 'success', paired)
            self.assertEqual(client.get(paired['originalImageUrl']).status_code, 200)
            self.assertEqual(client.get(paired['purifiedImageUrl']).status_code, 200)
            vision.assert_called_once()

    def test_tokenhub_image_extractor_accepts_stream_and_json(self):
        url = 'https://reference-123456.cos.ap-guangzhou.myqcloud.com/side.jpg'
        image = {'choices': [{'delta': {'type': 'image', 'image': {'url': url}}}]}
        self.assertEqual(_image_url(httpx.Response(200, json=image)), url)
        stream = '\n'.join([
            'data: {"choices":[{"delta":{"type":"text","text":"preparing"}}]}',
            'data: ' + json.dumps(image),
            'data: [DONE]',
        ])
        response = httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, text=stream)
        self.assertEqual(_image_url(response), url)

    def await_task(self, client, task_id, done):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            response = client.get(f'/api/task/{task_id}')
            self.assertEqual(response.status_code, 200, response.text)
            data = response.json()
            if done(data):
                return data
            time.sleep(.25)
        self.fail(f'Task did not finish: {data}')

    def test_offline_reconstruction_refinement_history_and_downstream(self):
        image = SAMPLE
        with tempfile.TemporaryDirectory(dir=config.OUTPUT_DIR) as folder, \
             patch.object(storage, 'DB_PATH', str(Path(folder) / 'test.sqlite3')), \
             patch.object(config, 'OUTPUT_DIR', folder), \
             patch.dict(os.environ, {'QJQN_PRELOAD_MODELS': 'false', 'QJQN_BIREFNET_ONNX': '', 'U2NET_HOME': folder}), \
             TestClient(app) as client:
            registered = client.post('/api/auth/register', json={'username': 'agent3d-test', 'password': 'agent3d-test-pass'})
            self.assertEqual(registered.status_code, 200, registered.text)
            health = client.get('/health')
            self.assertEqual(health.status_code, 200, health.text)
            self.assertIn({'name': 'silhouette', 'available': True}, health.json()['singleImageEngines'])
            request = client.post('/api/reconstruct/agentic', data={'engine': 'silhouette'},
                                  files={'file': ('vessel.jpg', image.read_bytes(), 'image/jpeg')})
            self.assertEqual(request.status_code, 202, request.text)
            task_id = request.json()['taskId']
            status = self.await_task(client, task_id, lambda data: data['status'] != 'processing')
            self.assertEqual(status['status'], 'success', status.get('error'))
            self.assertEqual(status['diagnosis']['source'], 'unavailable')
            self.assertEqual(status['currentVersion'], 'v1')
            for key in ('modelUrl', 'renderUrl', 'heatmapUrl'):
                response = client.get(status['versions'][0][key])
                self.assertEqual(response.status_code, 200, response.text[:100])
            purified = status['purifiedImageUrl']
            self.assertEqual(client.get(purified).headers['content-type'], 'image/png')
            ticket = client.get('/api/files/access', params={'path': purified}).json()['url']
            with TestClient(app, base_url='http://testserver') as stranger:
                self.assertEqual(stranger.get(purified).status_code, 401)
                self.assertEqual(stranger.get(ticket).status_code, 200)
            self.assertEqual(client.get(f'/files/{task_id}/evidence.png').status_code, 404)

            old_version = status['versions'][0]
            def rename_record(record):
                record['porcelain']['name'] = '器物·已命名'
                return record

            storage.mutate_reconstruction(task_id, rename_record)
            for payload, code in [
                ({'instruction': '不要压扁侧面', 'mode': 'fast'}, 422),
                ({'instruction': '重绘双耳', 'mode': 'deep'}, 503),
                ({'instruction': '压扁一点', 'baseVersion': 'v9'}, 404),
            ]:
                response = client.post(f'/api/models/{task_id}/refine', json=payload)
                self.assertEqual(response.status_code, code, response.text)
            response = client.post(f'/api/models/{task_id}/refine',
                                   json={'instruction': '压扁一点', 'mode': 'fast', 'baseVersion': 'v1'})
            self.assertEqual(response.status_code, 202, response.text)
            status = self.await_task(client, task_id, lambda data: data.get('refinement', {}).get('status') != 'processing')
            self.assertEqual(status['refinement']['status'], 'success', status['refinement'])
            self.assertEqual(status['currentVersion'], 'v2')
            self.assertEqual(storage.reconstruction(task_id)['porcelain']['name'], '器物·已命名')
            first, second = status['versions']
            self.assertEqual(first, old_version)
            self.assertEqual(second['parentId'], 'v1')
            self.assertLess(second['assessment']['measurements']['depthRatio'], first['assessment']['measurements']['depthRatio'])
            self.assertEqual(second['assessment']['basis'], 'geometry')

            model = client.get(f'/api/model/{task_id}').json()
            self.assertEqual(model['modelUrl'], second['modelUrl'])
            for route in ('/api/measure', '/api/quality'):
                result = client.post(route, json={'modelUrl': model['modelUrl']})
                self.assertEqual(result.status_code, 200, result.text)
            result = client.post('/api/fingerprint/search', json={'modelUrl': model['modelUrl'], 'top': 2})
            self.assertEqual(result.status_code, 200, result.text)
            historical = client.get(f'/api/model/{task_id}', params={'version': 'v1'}).raise_for_status().json()
            self.assertEqual((historical['selectedVersion'], historical['currentVersion']), ('v1', 'v2'))
            self.assertEqual(historical['modelUrl'], first['modelUrl'])
            self.assertEqual(historical['porcelain']['params'], first['geometry']['params'])
            old_fingerprint = client.post('/api/fingerprint/search', json={'modelUrl': first['modelUrl']}).raise_for_status().json()
            self.assertEqual(old_fingerprint['fingerprint'], historical['porcelain']['fingerprint'])
            self.assertEqual(client.get(f'/api/model/{task_id}', params={'version': 'v999'}).status_code, 404)
            self.assertEqual(client.get('/api/models?mode=agentic&summary=true').json()['items'][0]['currentVersion'], 'v2')
            with patch('app.agent_pipeline.refine_scene', side_effect=ValueError('算子测试失败')):
                failed = client.post(f'/api/models/{task_id}/refine', json={'instruction': '压扁一点'})
                self.assertEqual(failed.status_code, 202, failed.text)
                status = self.await_task(client, task_id, lambda data: data['refinement']['status'] != 'processing')
                self.assertEqual(status['refinement']['status'], 'error')
                self.assertEqual(status['currentVersion'], 'v2')
                self.assertEqual(len(status['versions']), 2)
            entered, release = Event(), Event()

            def delayed_refinement(scene, actions):
                if 'floor' in actions:
                    entered.set()
                    release.wait(8)
                    raise ValueError('已取消的算子结束')
                return refine_scene(scene, actions)

            with patch('app.agent_pipeline.refine_scene', side_effect=delayed_refinement):
                try:
                    older = client.post(f'/api/models/{task_id}/refine', json={'instruction': '切平底部残留'})
                    self.assertEqual(older.status_code, 202, older.text)
                    self.assertTrue(entered.wait(5))
                    duplicate = client.post(f'/api/models/{task_id}/refine', json={'instruction': '压扁一点'})
                    self.assertEqual(duplicate.status_code, 409, duplicate.text)
                    self.assertEqual(client.delete(f'/api/task/{task_id}').status_code, 200)
                    newer = client.post(f'/api/models/{task_id}/refine', json={'instruction': '加厚一点', 'baseVersion': 'v1'})
                    self.assertEqual(newer.status_code, 202, newer.text)
                finally:
                    release.set()
                status = self.await_task(client, task_id, lambda data: data['refinement']['status'] != 'processing')
                self.assertEqual(status['refinement']['status'], 'success', status['refinement'])
                self.assertEqual(status['versions'][-1]['parentId'], 'v1')
                self.assertNotEqual(status['currentVersion'], older.json()['refinement']['version'])
            self.assertEqual(client.delete(f'/api/models/{task_id}').status_code, 200)
            self.assertEqual(client.get(second['modelUrl']).status_code, 404)

    def test_cloud_workflow_retains_best_of_two_retries(self):
        original = SAMPLE.read_bytes()
        mesh = trimesh.creation.revolve([[0, 0], [4, 0], [8, 8], [8, 14], [6, 20], [2, 24], [2, 30], [0, 30]],
                                       transform=trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
        glb = trimesh.Scene(mesh).export(file_type='glb')
        diagnosis = {**diagnose(original, use_vision=False), 'source': 'vlm', 'type': '抱月瓶',
                     'flatProfile': True, 'depthRatio': .33}
        opinions = [
            {'score': 50, 'critical': True, 'defects': ['底座粘连'], 'repair': '修复器足'},
            {'score': 75, 'critical': False, 'defects': ['侧面仍需校准'], 'repair': '继续修复侧面'},
            {'score': 42, 'critical': True, 'defects': ['附件缺损'], 'repair': '修复附件'},
            {'score': 81, 'critical': False, 'defects': [], 'repair': None},
            ProviderError('视觉服务临时失败'),
        ]
        with tempfile.TemporaryDirectory(dir=config.OUTPUT_DIR) as folder, \
             patch.object(storage, 'DB_PATH', str(Path(folder) / 'test.sqlite3')), \
             patch.object(config, 'OUTPUT_DIR', folder), \
             patch.dict(os.environ, {'QJQN_PRELOAD_MODELS': 'false', 'QJQN_BIREFNET_ONNX': '',
                                     'QJQN_GEMINI_IMAGE_MODEL': '', 'TOKENHUB_API_KEY': '', 'U2NET_HOME': folder}), \
             patch('app.hunyuan_cloud_engine.is_available', return_value=True), \
             patch('app.agent_pipeline.provider_status', return_value={'visionConfigured': True}), \
             patch('app.agent_pipeline.image_edit_configured', return_value=True), \
             patch('app.agent_pipeline.diagnose', return_value=diagnosis), \
             patch('app.agent_pipeline.synthesize', return_value=(dict.fromkeys(('right', 'back', 'left'), original), {})), \
             patch('app.agent_pipeline.reconstruct_cloud', return_value=glb) as cloud, \
             patch('app.render_critic.vision_completion', side_effect=opinions) as vision, \
             TestClient(app) as client:
            registration = client.post('/api/auth/register', json={'username': 'agent3d-cloud', 'password': 'agent3d-test-pass'})
            self.assertEqual(registration.status_code, 200, registration.text)
            response = client.post('/api/reconstruct/agentic', data={'engine': 'hunyuan_cloud', 'maxRefineRounds': 2},
                                   files={'file': ('vessel.jpg', original, 'image/jpeg')})
            self.assertEqual(response.status_code, 202, response.text)
            task_id = response.json()['taskId']
            data = self.await_task(client, task_id, lambda status: status['status'] != 'processing')
            self.assertEqual(data['status'], 'success', data.get('error'))
            self.assertEqual([version['id'] for version in data['versions']], ['v1', 'v2', 'v3'])
            self.assertEqual(data['currentVersion'], 'v2')
            self.assertEqual(cloud.call_count, 3)
            self.assertEqual(set(cloud.call_args.args[3]), {'right', 'back', 'left'})
            self.assertEqual(set(data['multiviewUrls']), {'right', 'back', 'left'})
            for basis, expected_note in [('geometry-vision', '视觉 50%'), ('geometry', '视觉服务调用失败')]:
                response = client.post(f'/api/models/{task_id}/refine', json={
                    'instruction': '只压扁肚子别压扁脖子', 'mode': 'fast', 'baseVersion': 'v2',
                })
                self.assertEqual(response.status_code, 202, response.text)
                data = self.await_task(client, task_id, lambda status: status['refinement']['status'] != 'processing')
                self.assertEqual(data['refinement']['status'], 'success', data['refinement'])
                self.assertEqual(data['versions'][-1]['assessment']['basis'], basis)
                self.assertIn(expected_note, data['versions'][-1]['assessment']['note'])
            self.assertIn('颈口压成薄片', vision.call_args.args[2])
            self.assertEqual(vision.call_count, 5)
            self.assertEqual(cloud.call_count, 3)

    def test_cloud_request_contracts(self):
        glb = trimesh.Scene(trimesh.creation.box()).export(file_type='glb')
        references = {'right': b'right', 'back': b'back', 'left': b'left'}

        def tencent_api(request):
            if request.method == 'GET':
                self.assertNotIn('authorization', request.headers)
                return httpx.Response(200, content=glb)
            self.assertTrue(request.headers['authorization'].startswith('TC3-HMAC-SHA256 Credential=test-id/'))
            body = json.loads(request.content)
            if request.headers['x-tc-action'] == 'SubmitHunyuanTo3DProJob':
                self.assertTrue(body['EnablePBR'])
                self.assertEqual(body['ImageBase64'], 'ZnJvbnQ=')
                self.assertEqual([entry['ViewType'] for entry in body['MultiViewImages']], list(references))
                return httpx.Response(200, json={'Response': {'JobId': 'test-job'}})
            self.assertEqual(body, {'JobId': 'test-job'})
            return httpx.Response(200, json={'Response': {
                'Status': 'DONE', 'ResultFile3Ds': [{'Type': 'GLB', 'Url': 'https://cos.ap-guangzhou.myqcloud.com/result.glb'}],
            }})

        uploaded = []
        def tripo_api(request):
            if request.url.host == 'cdn.tripo3d.ai':
                self.assertNotIn('authorization', request.headers)
                return httpx.Response(200, content=glb)
            self.assertEqual(request.headers['authorization'], 'Bearer test-token')
            if request.url.path == '/v3/files':
                uploaded.append(f'test-token-{len(uploaded) + 1}')
                return httpx.Response(200, json={'code': 0, 'data': {'file_token': uploaded[-1]}})
            if request.method == 'POST':
                self.assertTrue(request.url.path.endswith('/multiview-to-model'))
                body = json.loads(request.content)
                self.assertEqual(body['inputs'], [
                    {'front': uploaded[0]}, {'right': uploaded[1]}, {'back': uploaded[2]}, {'left': uploaded[3]},
                ])
                self.assertTrue(body['pbr'])
                return httpx.Response(200, json={'code': 0, 'data': {'task_id': 'test-job'}})
            return httpx.Response(200, json={'code': 0, 'data': {
                'status': 'success', 'output': {'model_url': 'https://cdn.tripo3d.ai/result.glb'},
            }})

        for engine, handler, environment in (
            (hunyuan_cloud_engine, tencent_api, {'TENCENTCLOUD_SECRET_ID': 'test-id', 'TENCENTCLOUD_SECRET_KEY': 'test-key', 'TOKENHUB_API_KEY': ''}),
            (tripo_cloud_engine, tripo_api, {'TRIPO_API_KEY': 'test-token'}),
        ):
            with self.subTest(engine=engine.__name__), patch.dict(os.environ, environment):
                client = httpx.Client(transport=httpx.MockTransport(handler))
                with patch.object(engine.httpx, 'Client', return_value=client):
                    self.assertEqual(engine.reconstruct(b'front', lambda *args: None, views=references), glb)

    def test_tokenhub_submits_pbr_and_keeps_key_off_cos(self):
        glb = trimesh.Scene(trimesh.creation.box()).export(file_type='glb')
        calls = []

        def api(request):
            calls.append((request.url.host, request.url.path))
            if request.method == 'GET':
                self.assertNotIn('authorization', request.headers)
                return httpx.Response(200, content=glb)
            self.assertEqual(request.headers['authorization'], 'Bearer tokenhub-test-key')
            self.assertEqual(request.url.host, 'tokenhub.tencentmaas.com')
            payload = json.loads(request.content)
            if request.url.path.endswith('/submit'):
                self.assertEqual(payload, {
                    'model': 'hy-3d-3.1', 'image_base64': 'ZnJvbnQ=', 'enable_pbr': True, 'face_count': 120000,
                    'multi_view_images': [{'view_type': 'right', 'view_image_url': 'https://asset.cos.ap-guangzhou.tencentcos.cn/right.jpg'}],
                })
                return httpx.Response(200, json={'id': 'job-1', 'status': 'queued'})
            self.assertEqual(payload, {'model': 'hy-3d-3.1', 'id': 'job-1'})
            return httpx.Response(200, json={
                'status': 'completed', 'data': [{'type': 'glb', 'url': 'https://asset.cos.ap-guangzhou.tencentcos.cn/result.glb'}],
            })

        with patch.dict(os.environ, {
            'TOKENHUB_API_KEY': 'tokenhub-test-key',
            'QJQN_TOKENHUB_ENDPOINT': 'https://tokenhub.tencentmaas.com',
            'QJQN_TOKENHUB_3D_MODEL': 'hy-3d-3.1',
        }):
            self.assertTrue(hunyuan_cloud_engine.is_available())
            self.assertTrue(hunyuan_cloud_engine.uses_hosted_views())
            client = httpx.Client(transport=httpx.MockTransport(api))
            with patch.object(hunyuan_cloud_engine.httpx, 'Client', return_value=client):
                self.assertEqual(hunyuan_cloud_engine.reconstruct(
                    b'front', lambda *_: None, views={'right': 'https://asset.cos.ap-guangzhou.tencentcos.cn/right.jpg'},
                ), glb)
        self.assertEqual(calls, [
            ('tokenhub.tencentmaas.com', '/v1/api/3d/submit'),
            ('tokenhub.tencentmaas.com', '/v1/api/3d/query'),
            ('asset.cos.ap-guangzhou.tencentcos.cn', '/result.glb'),
        ])

    def test_critic_renders_pbr_base_color(self):
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.new('RGB', (4, 4), (15, 45, 230)),
                baseColorFactor=[1., 1., 1., 1.],
            ),
        )
        pixels = np.asarray(_render([mesh], mesh.bounds), dtype=int)
        self.assertGreater(int((pixels[:, :, 2] - pixels[:, :, 0] > 100).sum()), 10000)


if __name__ == '__main__':
    unittest.main()
