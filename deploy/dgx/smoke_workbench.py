"""Run an actual paired inference through the authenticated platform, then its teaching APIs."""
from contextlib import ExitStack
import argparse
import getpass
import json
import os
import time
from pathlib import Path

import httpx


def run(url, username, password, front, right, out, register, left=None, back=None, category="梅瓶"):
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=url, timeout=120., trust_env=False) as c:
        c.post('/api/auth/'+('register' if register else 'login'),
               json={'username':username, 'password':password}).raise_for_status()
        with ExitStack() as stack:
            files={key:(p.name,stack.enter_context(p.open('rb'))) for key,p in
                   [('file',front),('side_image',right),('left_image',left),('back_image',back)] if p}
            started=c.post('/api/reconstruct/agentic',files=files,
                           data={'engine':'dgx','enableMultiview':'true','maxRefineRounds':'0'})
        started.raise_for_status()
        task=started.json()['taskId']
        deadline=time.monotonic()+3600
        last=None
        while time.monotonic()<deadline:
            data=c.get('/api/task/'+task).raise_for_status().json()
            if last!=data['stage']:
                last=data['stage'];print(task,last,flush=True)
            if data['status']!='processing':
                break
            time.sleep(4)
        if data['status']!='success':
            raise RuntimeError(data.get('error') or data['stage'])
        data=c.get('/api/model/'+task).raise_for_status().json()
        model=data['modelUrl']
        payload={'modelUrl':model}
        results={}
        for route,body in (
            ('measure',payload),('quality',payload),
            ('compare',{'leftId':task,'leftModelUrl':model,'rightId':'cma-119681'}),
            ('fingerprint/search',{**payload,'top':3}),
            ('evolution/match',{**payload,'category':category,'features':[]}),
            ('explain/all',{**payload,'porcelainId':task,'name':category,'category':category})):
            results[route]=c.post('/api/'+route,json=body).raise_for_status().json()
        (out/'published.glb').write_bytes(c.get(model).raise_for_status().content)
        (out/'inspection.png').write_bytes(c.get(next(v['renderUrl'] for v in data['versions'] if v['id']==data['currentVersion'])).raise_for_status().content)
        from verify_glb import inspect
        report=dict(taskId=task, version=data['currentVersion'], method=data['porcelain']['modelMethod'],
                    versions=[{'id':v['id'],'source':v['source'],'assessment':v['assessment']} for v in data['versions']],
                    side=data['diagnosis']['sideEvidence'], published=inspect(out/'published.glb'), downstream=results)
        # Signed file URLs expire; do not publish them in experiment reports.
        report['side']={k:v for k,v in report['side'].items() if not k.endswith('Url')}
        (out/'acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('accepted',report['published'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('front','right','out'):p.add_argument(name,type=Path)
    p.add_argument('--url',default='http://127.0.0.1:8774')
    p.add_argument('--username',required=True)
    p.add_argument('--category', default='梅瓶')
    p.add_argument('--left',type=Path)
    p.add_argument('--back',type=Path)
    p.add_argument('--register',action='store_true')
    a=p.parse_args()
    run(a.url,a.username,os.environ.get('QJQN_SMOKE_PASSWORD') or getpass.getpass(),
        a.front,a.right,a.out,a.register,a.left,a.back,a.category)
