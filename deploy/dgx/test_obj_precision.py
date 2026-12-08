"""Run on the deployed DGX against the actual patched Hunyuan OBJ writer."""
import io
import sys
import unittest

import numpy as np

from infer import ROOT
RENDERER = ROOT / "src/paint/hy3dpaint/DifferentiableRenderer"


class TestPositionSerialization(unittest.TestCase):
    @unittest.skipUnless((RENDERER / "mesh_utils.py").is_file(), "needs deployed Hunyuan renderer")
    def test_real_flask_neighboring_positions_round_trip(self):
        sys.path.insert(0, str(RENDERER))
        self.addCleanup(sys.path.remove, str(RENDERER))
        from mesh_utils import _create_obj_content
        xyz = np.array([[.6282677054, -.0344619416, -.0874803141],
                        [.6282677076, -.0344620127, -.0874803406],
                        [.627126, -.029160, -.092782]], dtype=np.float32)
        self.assertEqual(len(np.unique(np.char.mod("%.6f", xyz), axis=0)), 2)
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        lines = _create_obj_content(xyz, uv, faces, faces, "probe").splitlines()
        points = np.loadtxt(io.StringIO("\n".join(x[2:] for x in lines if x.startswith("v "))),
                            dtype=np.float32)
        np.testing.assert_array_equal(points, xyz)
        self.assertIn("f 1/1 2/2 3/3", lines)
        self.assertEqual(sum(x.startswith("vt ") for x in lines), 3)


if __name__ == "__main__":
    unittest.main()
