"""用已下载照片生成有纹饰的馆藏 GLB；修复现有上传模型的纹理。"""
import argparse
import json
import sqlite3
from pathlib import Path
import trimesh
from PIL import Image
from app import config,storage
from app.catalog_mouths import CATALOG_MOUTHS
from app.photo_surface import PHOTO_SURFACE_VERSION,collection_surface,photo_surface,apply_photo_texture,export_photo_model,retouch_collection_texture

def main():
    parser=argparse.ArgumentParser()
    scope=parser.add_mutually_exclusive_group()
    scope.add_argument('--uploaded-only',action='store_true')
    scope.add_argument('--collection-only',action='store_true')
    scope.add_argument('--catalog-textures',action='store_true',help='更新馆藏纹理和已标注的器口及附件')
    scope.add_argument('--artifact',help='只更新指定馆藏编号')
    scope.add_argument('--retouch-artifact',help='只重做指定馆藏编号的环绕纹理')
    args=parser.parse_args()
    seed=storage.DATA_DIR/'artifacts.json';media=storage.DATA_DIR/'images'
    if not args.uploaded_only:
        items=json.loads(seed.read_text(encoding='utf-8'))
        target = args.artifact or args.retouch_artifact
        if target and not any(item['id']==target for item in items):
            parser.error(f'找不到馆藏：{target}')
        update = retouch_collection_texture if args.retouch_artifact else collection_surface
        for i,item in enumerate(items):
            if target and item['id']!=target:continue
            if args.catalog_textures and item['id'] not in CATALOG_MOUTHS:
                if item.get('textureProjection', {}).get('geometry') == 'front-silhouette':
                    continue
                items[i]=retouch_collection_texture(item,media)
            else:
                items[i]=update(item,media)
            print('TEXTURED_COLLECTION',item['id'],flush=True)
        temporary=seed.with_suffix('.json.building')
        temporary.write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(seed)
    if args.collection_only or args.catalog_textures or args.artifact or args.retouch_artifact:
        return
    processed={}
    for database in [Path(storage.DB_PATH),Path(config.BASE_DIR)/'cache'/'smoke.sqlite3']:
        if not database.exists():continue
        db=sqlite3.connect(database)
        try:
            for task_id,data in db.execute("SELECT id,data FROM reconstructions WHERE json_extract(data,'$.status')='success'").fetchall():
                task=json.loads(data)
                if task.get('mode') == 'multiview' or not task.get('porcelain'):continue
                projection=task.get('textureProjection',{})
                if projection.get('geometry')=='front-silhouette' or projection.get('version',0)>=PHOTO_SURFACE_VERSION:continue
                image_path=Path(config.OUTPUT_DIR,f'{task_id}.jpg');mesh_path=Path(config.OUTPUT_DIR,f'{task_id}.glb')
                if not image_path.is_file() or not mesh_path.is_file():continue
                if task_id not in processed:
                    with Image.open(image_path) as image:
                        _,atlas,projection=photo_surface(image)
                    mesh=trimesh.load(mesh_path,force='mesh',process=False)
                    preview_path=Path(config.OUTPUT_DIR,f'{task_id}.preview.glb')
                    low=(
                        trimesh.load(preview_path,force='mesh',process=False)
                        if preview_path.is_file()
                        else mesh.simplify_quadric_decimation(face_count=min(18000,len(mesh.faces)))
                    )
                    mesh=apply_photo_texture(mesh,atlas);export_photo_model(mesh,mesh_path)
                    low=apply_photo_texture(low,atlas)
                    export_photo_model(low,preview_path)
                    processed[task_id]=projection
                task['textureProjection']=processed[task_id]
                task['porcelain']['textureProjection']=processed[task_id]
                task['modelUrl']=f'/files/{task_id}/mesh.glb?v=photo-{PHOTO_SURFACE_VERSION}'
                task['porcelain']['modelUrl']=task['modelUrl']
                task['previewUrl']=f'/files/{task_id}/preview.glb?v=photo-{PHOTO_SURFACE_VERSION}'
                if task.get('report'):
                    task['report']['note']='表面可观测性根据法线朝向估计。正面纹饰来自照片，背面采用正面镜像纹理。'
                db.execute('UPDATE reconstructions SET data=? WHERE id=?',(json.dumps(task,ensure_ascii=False),task_id))
                print('TEXTURED_UPLOAD',task_id,flush=True)
            db.commit()
        finally:db.close()

if __name__=='__main__':main()
