"""Trace positional welds on one retained DGX run. No GPU or mutable mesh operations."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def census(vertices, faces):
    positions, index = np.unique(vertices, axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces]
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, incidence = np.unique(pairs, axis=0, return_counts=True)
    return dict(positions=len(positions), faces=len(faces),
                boundary_edges=int((incidence == 1).sum()),
                nonmanifold_edges=int((incidence > 2).sum()),
                examples=[dict(xyz=positions[e].tolist(), incident_faces=int(n))
                          for e, n in zip(edges[incidence > 2][:4], incidence[incidence > 2][:4])])


def trace(job):
    mesh = trimesh.load(job / "paint-input.obj", force="mesh", process=False)
    xyz = np.asarray(mesh.vertices).astype(np.float32)
    report = {"paint_input_float32": census(xyz, mesh.faces)}
    for name, fmt in [("old_position_format", "%.6f"), ("new_position_format", "%.9g")]:
        # Change only text precision, on the same face indices and coordinates.
        encoded = np.char.mod(fmt, xyz).astype(np.float32)
        report[name] = census(encoded, mesh.faces)
        report[name]["float32_positions_round_trip"] = bool(np.array_equal(xyz, encoded))
    for name in ["paint.obj", "result.glb"]:
        painted = trimesh.load(job / name, force="mesh", process=False)
        report[name] = census(np.asarray(painted.vertices).astype(np.float32), painted.faces)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    print(json.dumps(trace(parser.parse_args().job), indent=2))
