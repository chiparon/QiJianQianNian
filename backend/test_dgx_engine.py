import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from app import dgx_engine, reconstruction_engine


class DGXTests(unittest.TestCase):
    def test_explicit_only_and_requires_healthy_worker(self):
        self.assertIn("dgx", reconstruction_engine.AGENT_ENGINES)
        self.assertNotIn("dgx", reconstruction_engine.CLOUD_ENGINES)
        self.assertEqual(reconstruction_engine.multiview_transport("dgx"), "inline")
        with patch.dict("os.environ", {"QJQN_DGX_URL": ""}):
            self.assertFalse(dgx_engine.is_available())

    def test_single_photo_rejected_before_remote_request(self):
        with self.assertRaises(ValueError):
            dgx_engine.reconstruct_to(None, b"front", {}, lambda *_: None)

    def test_posts_labeled_views_and_keeps_response_bytes(self):
        original = httpx.Client
        def handle(req):
            payload = req.read()
            for label in [b'name="front"', b'name="right"', b'name="back"']:
                self.assertIn(label, payload)
            return httpx.Response(200, content=b"geometry-and-material")
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"QJQN_DGX_URL":"http://localhost"}), \
             patch.object(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw)):
            p = Path(directory) / "test.glb"
            dgx_engine.reconstruct_to(p, b"front", {"right": b"R", "back": b"B"}, lambda *_:None)
            self.assertEqual(p.read_bytes(), b"geometry-and-material")


if __name__ == "__main__":
    unittest.main()
