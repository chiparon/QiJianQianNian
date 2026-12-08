"""Create labeled synthetic orthographic views for a reproducible porcelain test.
The mesh and photos are from the project's Cleveland Museum of Art record.
These renders are controls and do not constitute independent museum photographs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'backend'))
from app.render_critic import _surface_samples, _project
from app.image_purifier import purify
from app.vision_diagnose import diagnose


def prepare(out, flat):
    data=root/'backend/data/images'
    out.mkdir(parents=True, exist_ok=True)
    scene=trimesh.load_scene(data/'cma-119681.glb', process=False)
    if flat:
        from app.interactive_refine import refine_scene
        scene=refine_scene(scene,{'depth':.40})
    points, colors, normals=_surface_samples(scene.dump(), 900000)
    points-=scene.bounds.mean(axis=0)
    scale=400/np.ptp(scene.bounds,axis=0).max()
    for name,h,axis,sign in [('front',points[:,0],2,1),('right',-points[:,2],0,1),
                              ('back',-points[:,0],2,-1),('left',points[:,2],0,-1)]:
        source=out/(name+'-source.png')
        if name=='front' and not flat:
            source=data/'cma-119681.jpg'
        else:
            image=_project(h,points[:,1],points[:,axis]*sign,normals[:,axis]*sign,colors,448,scale)
            image.save(source)
        photo=source.read_bytes()
        rgba=purify(photo,diagnose(photo,use_vision=False))[0]
        rgba.save(out/(name+'.png'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--flat',action='store_true')
    args=p.parse_args()
    prepare(args.output,args.flat)
