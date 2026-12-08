"""Small deterministic fixtures for reflection and mask regression coverage."""
import base64
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.image_purifier import _birefnet_mask, _edit, _foreground, detect_reflection_cut, encode_image, measure_paired_depth
from app.foreground import model_cache_dir, remove_background
from app.providers import ProviderHTTPError


def mirrored_vessel():
    height, width, line = 300, 190, 230
    y, x = np.indices((height, width))
    rgb = np.full((height, width), 36, dtype=np.uint8)
    halfwidths = np.interp(y[:, 0], [0, 36, 90, 164, 208, 222, line], [0, 40, 58, 57, 30, 30, 21])
    body = (y >= 36) & (y < line) & (abs(x - 95) < halfwidths[:, None])
    texture = 158 + 30 * np.sin(x / 4.7) + 23 * np.cos((y + x) / 4.1)
    rgb[body] = texture[body]
    rgb[line - 2:line] = np.where(body[line - 2:line], 13, rgb[line - 2:line])
    mask = body.copy()
    rows = min(height - line, line)
    rgb[line:line + rows] = np.round(rgb[line - rows:line][::-1] * .57).astype(np.uint8)
    mask[line:line + rows] = body[line - rows:line][::-1]
    return Image.fromarray(rgb).convert('RGB'), mask, line


class ImagePurifierTest(unittest.TestCase):
    def test_paired_depth_normalizes_height_and_ignores_neck_openings(self):
        def vessel(size, width):
            y, x = np.indices((size, size)) / size
            body = ((x - .5) / width) ** 2 + ((y - .55) / .35) ** 2 < 1
            neck = (y >= .10) & (y < .30) & (abs(x - .5) < .045)
            handle_gap = (y < .27) & (abs(x - .58) < .02)
            rgba = Image.new('RGB', (size, size)).convert('RGBA')
            rgba.putalpha(Image.fromarray(np.where((body | neck) & ~handle_gap, 255, 0).astype('uint8')))
            return rgba

        front = vessel(320, .30)
        self.assertAlmostEqual(measure_paired_depth(front, vessel(220, .30))['ratio'], 1, delta=.02)
        self.assertAlmostEqual(measure_paired_depth(front, vessel(220, .12))['ratio'], .40, delta=.02)

    def test_real_flask_shadow_and_handle_when_weights_are_cached(self):
        if not (model_cache_dir() / 'u2netp.onnx').is_file():
            self.skipTest('run python -m app.foreground to cache the segmentation weights')
        photos = Path(__file__).resolve().parents[1] / 'docs/dgx-experiments/met-42505'
        masks = []
        for name in ('front-DP342648.jpg', 'side-DP342660.jpg'):
            with Image.open(photos / name) as image:
                rgba = remove_background(image)
            rgba.putalpha(rgba.getchannel('A').point(lambda v: 255 if v > 150 else 0))
            masks.append(rgba)
        front, side = [m.getchannel('A') for m in masks]
        self.assertEqual(front.getpixel((286, 225)), 0)    # right handle opening
        self.assertEqual(side.getpixel((351, 380)), 0)     # cast shadow
        self.assertEqual(side.getpixel((245, 400)), 255)   # painted body
        ratio = measure_paired_depth(*masks)['ratio']
        self.assertTrue(.62 < ratio < .65, ratio)

    def test_detects_foot_seam_and_discards_reflection(self):
        image, mask, line = mirrored_vessel()
        with patch('app.image_purifier._segment', return_value=(mask, 'fixture', [])):
            front, _, _, cut = _foreground(image, {'hasReflection': True, 'bottomCut': None})
        self.assertEqual(cut['source'], 'auto')
        self.assertAlmostEqual(cut['row'], line, delta=4)
        self.assertGreater(cut['removedPixels'], 2000)
        self.assertGreater(front.height, 180)

    def test_ordinary_trailing_shadow_is_not_a_reflection(self):
        image, mask, line = mirrored_vessel()
        no_reflection = np.asarray(image).copy()
        no_reflection[line:] = 55
        mask[line:] = False
        self.assertIsNone(detect_reflection_cut(Image.fromarray(no_reflection), mask))

    def test_manual_override_respects_foreground_safety_check(self):
        image, mask, line = mirrored_vessel()
        with patch('app.image_purifier._segment', return_value=(mask, 'fixture', [])):
            _, _, _, metadata = _foreground(image, {}, manual_cut=(line + 2) / image.height)
            _, _, notes, rejected = _foreground(image, {}, manual_cut=.48)
        self.assertEqual(metadata['source'], 'manual')
        self.assertEqual(metadata['row'], line + 2)
        self.assertIsNone(rejected)
        self.assertTrue(notes)

    def test_mask_recovers_uncertain_border_and_preserves_hole(self):
        logits = np.full((32, 35), -8.0)
        logits[4:28, 4:31] = 8
        logits[9:19, 9:16] = -3
        logits[4, 20] = -.4
        mask = _birefnet_mask(logits)
        self.assertTrue(mask[4, 20])
        self.assertFalse(mask[9:19, 9:16].any())

    def test_weak_segmentation_cannot_send_a_notched_body_to_generation(self):
        y, x = np.indices((210, 180))
        mask = ((x - 90) / 70) ** 2 + ((y - 105) / 85) ** 2 < 1
        damaged = mask.copy()
        damaged[119:135, :45] = False
        image = Image.new('RGB', (180, 210), '#e6e1d7')
        with patch('app.image_purifier._segment', return_value=(damaged, 'GrabCut', [])):
            with self.assertRaisesRegex(ValueError, '器身边缘留下明显缺口'):
                _foreground(image)
        with patch('app.image_purifier._segment', return_value=(mask, 'BiRefNet', [])):
            front, _, notes, cut = _foreground(image, {'hasReflection': True, 'bottomCut': .77})
        self.assertEqual(front.size, image.size)
        np.testing.assert_array_equal(np.asarray(front.getchannel('A')) > 0, mask)
        self.assertIsNone(cut)
        self.assertTrue(notes)

    @patch.dict(os.environ, {'QJQN_GEMINI_IMAGE_MODEL': 'fixture', 'GEMINI_API_KEY': 'fixture', 'TOKENHUB_API_KEY': ''})
    def test_gemini_retries_only_on_explicit_modality_rejection(self):
        payload = base64.b64encode(encode_image(Image.new('RGB', (20, 20)))).decode()
        valid = {'candidates': [{'content': {'parts': [{'text': 'fixture'}, {'inlineData': {'data': payload}}]}}]}
        with patch('app.image_purifier.post_json', side_effect=[ProviderHTTPError(400, 'unsupported responseModalities'), valid]) as post:
            image, _ = _edit('fixture')
        self.assertEqual(image.size, (20, 20))
        self.assertEqual([call.args[1]['generationConfig']['responseModalities'] for call in post.call_args_list],
                         [['TEXT', 'IMAGE'], ['IMAGE']])
        with patch('app.image_purifier.post_json', side_effect=ProviderHTTPError(429, 'quota')) as post:
            with self.assertRaises(ProviderHTTPError):
                _edit('fixture')
        post.assert_called_once()
