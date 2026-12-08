"""Validate the embedded maps and geometry before the workbench advertises readiness."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import trimesh


def inspect(path):
    with path.open('rb') as f:
        magic, version, length, n, typ = struct.unpack('<4s4I', f.read(20))
        if (magic, version, length, typ) != (b'glTF', 2, path.stat().st_size, 0x4e4f534a):
            raise ValueError('Invalid GLB')
        doc = json.loads(f.read(n))
    scene = trimesh.load_scene(path, process=False)
    parts = scene.dump()
    if not len(parts):
        raise ValueError('No mesh')
    mesh = trimesh.util.concatenate([trimesh.Trimesh(vertices=m.vertices, faces=m.faces, process=False) for m in parts])
    mesh.merge_vertices()
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Bad geometry')
    incidence = np.bincount(mesh.edges_unique_inverse)
    maps = []
    for m in parts:
        mat = m.visual.material
        if getattr(m.visual, 'uv', None) is None:
            raise ValueError('Missing UVs')
        item = {}
        for slot in ('baseColorTexture','metallicRoughnessTexture'):
            tex = getattr(mat, slot, None)
            if tex is None:
                raise ValueError('Missing ' + slot)
            item[slot] = list(tex.size)
        maps.append(item)
    if any('bufferView' not in image for image in doc['images']):
        raise ValueError('Expected embedded texture images')
    return dict(bytes=length, faces=len(mesh.faces), vertices=len(mesh.vertices),
                watertight=bool(mesh.is_watertight), maps=maps,
                boundary_edges=int(np.count_nonzero(incidence == 1)),
                nonmanifold_edges=int(np.count_nonzero(incidence > 2)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('glb', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.glb), indent=2))
