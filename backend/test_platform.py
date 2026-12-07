"""账号隔离、资料检索和学习记录的集成测试。"""
import io
import json
import os
import tempfile
import time
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
os.environ['QJQN_PRELOAD_MODELS']='false'
from PIL import Image
from fastapi.testclient import TestClient
from app.main import _recognize_for_reconstruction, app, startup
from app import storage
from app.platform_routes import learning_tasks
from app.providers import parse_object, post_json, provider_status, ProviderError, text_completion


class ProviderTests(unittest.TestCase):
    def test_offline_provider_only_uses_loopback(self):
        with patch.dict(os.environ, {'QJQN_OFFLINE_DEMO': '1', 'QJQN_LOCAL_VISION_MODEL': 'local',
                                     'QJQN_LOCAL_VISION_URL': 'http://example.org/v1', 'ATRIA_API_KEY': 'ignored'}), \
             patch('app.providers.post_json') as post:
            self.assertFalse(provider_status()['visionConfigured'])
            with self.assertRaises(ProviderError):
                text_completion([])
            post.assert_not_called()
            with patch.dict(os.environ, {'QJQN_LOCAL_VISION_URL': 'http://127.0.0.1:11439/v1'}):
                post.return_value = {'choices': [{'message': {'content': '{}'}}]}
                self.assertTrue(provider_status()['visionConfigured'])
                self.assertEqual(text_completion([]), '{}')
                self.assertEqual(post.call_args.args[0], 'http://127.0.0.1:11439/v1/chat/completions')

    def test_migrated_endpoint_html_error_stays_out_of_user_message(self):
        url = 'https://provider.example/v1/chat/completions'
        headers = Message()
        headers['Content-Type'] = 'text/html; charset=utf-8'
        with patch('app.providers.request.build_opener') as build_opener:
            opener = build_opener.return_value
            opener.open.side_effect = HTTPError(
                url, 405, 'Not Allowed', headers, io.BytesIO(b'<html>Migration notice</html>'),
            )
            with self.assertRaisesRegex(ProviderError, r'^模型服务返回 405。请核对模型服务的 API 地址。$'):
                post_json(url, {}, {}, 'test-key')
            sent_request = opener.open.call_args.args[0]
            self.assertEqual(sent_request.get_header('User-agent'), 'QiJianQianNian/1.0')


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.db=patch('app.storage.DB_PATH',str(Path(self.temp.name)/'test.sqlite3'));self.db.start()
        storage.initialize()
        self.client=TestClient(app)
        self.other=TestClient(app)
        self.user=self.client.post('/api/auth/register',json={'username':'甲用户','password':'correct-password'}).json()
        self.other_user=self.other.post('/api/auth/register',json={'username':'乙用户','password':'another-password'}).json()
        self.items=storage.artifacts()

    def tearDown(self):
        self.client.close();self.other.close();self.db.stop();self.temp.cleanup()

    def test_auth_and_expiration(self):
        self.assertEqual(self.client.get('/api/auth/me').json()['user']['id'],self.user['id'])
        self.assertEqual(TestClient(app).post('/api/auth/login',json={'username':'甲用户','password':'wrong-password'}).status_code,401)
        with storage.connect() as db:
            password=db.execute('SELECT password FROM users WHERE id=?',(self.user['id'],)).fetchone()[0]
            self.assertNotIn('correct-password',password)
            db.execute('UPDATE sessions SET expires=0 WHERE user_id=?',(self.user['id'],))
        self.assertEqual(self.client.get('/api/learning').status_code,401)

    def test_native_bearer_auth_and_scoped_file_ticket(self):
        native=TestClient(app)
        token=self.user['accessToken']
        headers={'Authorization':f'Bearer {token}'}
        self.assertEqual(native.get('/api/auth/me',headers=headers).json()['user']['id'],self.user['id'])
        task_id='22222222-2222-4222-8222-222222222222'
        storage.save_reconstruction(task_id,{'taskId':task_id,'status':'success','created':time.time()},self.user['id'])
        access=native.get('/api/files/access',params={'path':f'/files/{task_id}/mesh.glb?v=1'},headers=headers)
        self.assertEqual(access.status_code,200)
        self.assertIn(f'/files/{task_id}/mesh.glb?ticket=',access.json()['url'])
        self.assertEqual(self.other.get('/api/files/access',params={'path':f'/files/{task_id}/mesh.glb'}).status_code,404)
        self.assertEqual(native.post('/api/auth/logout',headers=headers).status_code,200)
        self.assertIsNone(native.get('/api/auth/me',headers=headers).json()['user'])

    def test_library_filters_and_sources(self):
        self.assertGreaterEqual(len(self.items),5)
        item=self.items[0]
        found=self.client.get('/api/artifacts',params={'dynasty':item['dynasty'],'category':item['category'],'q':item['name']}).json()['items']
        self.assertTrue(any(x['id']==item['id'] for x in found))
        for x in found:
            self.assertEqual(x['dynasty'],item['dynasty']);self.assertEqual(x['license'],'CC0');self.assertTrue(x['sources'])
        self.assertEqual(self.client.get('/api/porcelain/does-not-exist').status_code,404)

    def test_matching_respects_category(self):
        category=self.items[0]['category']
        matches=self.client.post('/api/evolution/match',json={'category':category,'features':[]}).json()['matches']
        self.assertEqual(len(matches),5)
        for match in matches:
            if match['porcelainId']: self.assertEqual(storage.artifact_by_id(match['porcelainId'])['category'],category)
        unknown=self.client.post('/api/evolution/match',json={'category':'不存在的器型','features':[]}).json()['matches']
        self.assertTrue(all(x['porcelainId'] is None and x['emptyReason'] for x in unknown))

    def test_favorites_progress_and_server_grading(self):
        item=self.items[0]
        self.assertEqual(self.client.post('/api/favorites/'+item['id']).status_code,200)
        self.client.post('/api/learning/events',json={'artifactId':item['id'],'durationSeconds':59})
        task=learning_tasks(True)[0]
        public=self.client.get('/api/learning/tasks').json()['items'][0]
        self.assertNotIn('correctAnswer',public)
        result=self.client.post('/api/learning/attempts',json={'taskId':task['id'],'answer':task['correctAnswer']}).json()
        self.assertTrue(result['correct'])
        summary=self.client.get('/api/learning').json()
        self.assertEqual(summary['completedTasks'],1);self.assertEqual(summary['durationSeconds'],59)
        self.assertIn(item['id'],summary['favorites'])
        self.assertEqual(self.other.get('/api/learning').json()['favorites'],[])
        self.client.post('/api/learning/attempts',json={'taskId':task['id'],'answer':task['correctAnswer']})
        self.assertEqual(self.client.get('/api/learning').json()['completedTasks'],1)

    def test_rag_binds_selected_artifact(self):
        item=self.items[0]
        with patch('app.knowledge.text_completion',return_value='馆方记载的工艺。[1]') as model:
            answer=self.client.post('/api/ask',json={'porcelainId':item['id'],'question':'这件器物是什么工艺？'}).json()
            self.assertEqual(answer['sources'][0]['url'],item['sources'][0]['url'])
            self.assertEqual(len(answer['sources']),1)
            prompt=model.call_args.args[0][-1]['content']
            self.assertIn(item['name'],prompt);self.assertIn(item['summary'],prompt)
        with patch('app.knowledge.text_completion',side_effect=ProviderError('服务超时')):
            self.assertEqual(self.client.post('/api/ask',json={'porcelainId':item['id'],'question':'制作工艺'}).status_code,502)

    def test_ask_uses_catalog_excerpts_without_text_key(self):
        item = self.items[0]
        with patch.dict(os.environ, {'ATRIA_API_KEY': ''}), patch('app.platform_routes.cached_explanations', return_value={}):
            for path, query in [
                ('/api/ask', {'question': '制作工艺'}),
                ('/api/ask/part', {'partId': 'mouth'}),
            ]:
                with self.subTest(path=path):
                    response = self.client.post(path, json={'porcelainId': item['id'], **query})
                    self.assertEqual(response.status_code, 200)
                    result = response.json()
                    self.assertIn('馆藏资料摘录', result['answer'])
                    self.assertIn(f'[1] {item["name"]}', result['answer'])
                    self.assertEqual(result['sources'][0]['url'], item['sources'][0]['url'])

    def test_model_privacy_persistence_and_restart(self):
        task_id='11111111-1111-4111-8111-111111111111'
        storage.save_reconstruction(task_id,{'taskId':task_id,'status':'success','porcelain':{'id':task_id},'created':time.time()},self.user['id'])
        self.assertEqual(self.client.get('/api/model/'+task_id).status_code,200)
        self.assertEqual(self.other.get('/api/model/'+task_id).status_code,404)
        self.assertEqual(self.other.get('/api/task/'+task_id).status_code,404)
        self.assertEqual(self.other.post('/api/models/'+task_id+'/save').status_code,404)
        self.assertEqual(self.other.post('/api/learning/events',json={'artifactId':task_id}).status_code,404)
        self.assertEqual(self.client.post('/api/models/'+task_id+'/save').status_code,200)
        storage._initialized=None
        self.assertTrue(self.client.get('/api/models').json()['items'][0]['saved'])
        storage.save_reconstruction('interrupted',{'status':'processing'},self.user['id'])
        startup();self.assertEqual(storage.reconstruction('interrupted')['status'],'error')

    def test_upload_validation_and_vision(self):
        self.assertEqual(TestClient(app).post('/api/reconstruct',files={'file':('image.jpg',b'invalid','image/jpeg')}).status_code,401)
        self.assertEqual(self.client.post('/api/reconstruct',files={'file':('image.jpg',b'invalid','image/jpeg')}).status_code,422)
        image=io.BytesIO();Image.new('RGB',(50,50),'white').save(image,format='PNG')
        with patch('app.platform_routes.vision_completion',return_value={'category':'碗','type':'白色碗','features':['宽口'],'note':'可见碗状器物'}):
            response=self.client.post('/api/recognize',files={'file':('image.png',image.getvalue(),'image/png')})
            self.assertEqual(response.json()['category'],'碗')
        self.assertEqual(parse_object('```json\n{"category":"罐"}\n```')['category'],'罐')
        with self.assertRaises(ProviderError):parse_object('[]')

    def test_reconstruction_continues_without_vision_provider(self):
        with patch('app.main.inspect_image',side_effect=ProviderError('模型服务尚未配置密钥')):
            recognition,warning=_recognize_for_reconstruction(b'valid-image-is-validated-before-worker')
        self.assertEqual(recognition['category'],'未知')
        self.assertEqual(recognition['type'],'上传器物')
        self.assertEqual(recognition['model'],'local-fallback')
        self.assertIn('本地重建',recognition['note'])
        self.assertIn('未配置密钥',warning)

    def test_health_exposes_non_blocking_model_preload_state(self):
        health=self.client.get('/health').json()
        self.assertTrue(health['ok'])
        self.assertIn(health['triposrModel']['status'],{'idle','loading','ready','error'})
        self.assertIn('stage',health['triposrModel'])
        self.assertIn(health['triposrModel']['device'],{'cpu','cuda'})

    def test_explanation_grading_uses_collection_evidence(self):
        task=next(x for x in learning_tasks(True) if x.get('inputType')=='text')
        with patch('app.platform_routes.text_completion',return_value='{"correct":true,"feedback":"表达了馆藏记载的工艺。"}') as model:
            result=self.client.post('/api/learning/attempts',json={'taskId':task['id'],'answer':task['correctAnswer']})
            self.assertTrue(result.json()['correct'])
            self.assertIn(task['correctAnswer'],model.call_args.args[0][-1]['content'])
        self.assertEqual(self.client.get('/api/learning').json()['completedTasks'],1)
        with patch('app.platform_routes.text_completion',return_value='{"correct":"yes"}'):
            self.assertEqual(self.client.post('/api/learning/attempts',json={'taskId':task['id'],'answer':'学生的解释文字'}).status_code,502)

if __name__=='__main__':unittest.main()
