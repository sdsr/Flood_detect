"""Focused regressions for mask overrides and portable rendering inputs.

Run with ``python -m unittest discover -s tests -p test_overlay_publish.py``.
No checkpoint is deserialized and no external FDMS install is needed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.water_edge_segmenter import odd_ellipse_kernel, postprocess_mask
from tools import apply_trained_flood_model_video as render


class MaskOverrideTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((100, 100), dtype=np.uint8)
        self.mask[20:80, 20:80] = 255
        self.mask[10, 10] = 255
        self.mask[50, 50] = 0

    def expected(self, opening, closing):
        result = self.mask.copy()
        if opening > 1:
            result = cv2.morphologyEx(result, cv2.MORPH_OPEN, odd_ellipse_kernel(opening))
        if closing > 1:
            result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, odd_ellipse_kernel(closing))
        return result

    def test_default_preserves_legacy_open_then_close(self):
        result = postprocess_mask(self.mask, min_area=0, kernel_size=3, border_margin=0)
        np.testing.assert_array_equal(result, self.expected(3, 3))

    def test_close_override_still_inherits_opening(self):
        result = postprocess_mask(self.mask, 0, 3, 0, close_kernel_size=5)
        np.testing.assert_array_equal(result, self.expected(3, 5))
        self.assertEqual(result[10, 10], 0)

    def test_open_override_still_inherits_closing(self):
        result = postprocess_mask(self.mask, 0, 3, 0, open_kernel_size=0)
        np.testing.assert_array_equal(result, self.expected(0, 3))
        self.assertEqual(result[50, 50], 255)

    def test_zero_explicitly_disables_both_operations(self):
        result = postprocess_mask(self.mask, 0, 3, 0, open_kernel_size=0, close_kernel_size=0)
        np.testing.assert_array_equal(result, self.mask)


class RendererInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.mp4'
        self.source.write_bytes(b'video placeholder; never decoded in these tests')
        self.model = self.root / 'model.pt'
        self.model.write_bytes(b'checkpoint placeholder; never deserialized')
        self.backend = self.root / 'fdms' / 'flood_traffic_ems' / 'backend'
        modules = self.backend / 'app' / 'ai'
        modules.mkdir(parents=True)
        for name in ('model.py', 'flood_seg_overlay.py'):
            (modules / name).write_text('# fixture\n', encoding='utf-8')
        self.ffmpeg = self.root / 'ffmpeg.exe'
        self.ffmpeg.write_bytes(b'executable placeholder; never executed')
        self.argv = [
            '--source', str(self.source), '--model', str(self.model),
            '--expected-sha256', render.sha256_file(self.model),
            '--backend-root', str(self.backend), '--ffmpeg', str(self.ffmpeg),
            '--output', str(self.root / 'output.mp4'), '--roi-preset', 'full-frame',
        ]

    def test_explicit_paths_and_sha_are_accepted(self):
        args = render.parse_args(self.argv)
        source, model, backend, ffmpeg = render.resolve_runtime_paths(args)
        self.assertEqual((source, model, backend, ffmpeg),
                         (self.source, self.model, self.backend, self.ffmpeg))
        self.assertIsNone(args.best_epoch)
        self.assertEqual(args.roi[0], (0.0, 0.0))

    def test_model_hash_mismatch_is_rejected_before_import_or_loading(self):
        args = render.parse_args(self.argv)
        self.model.write_bytes(b'changed model')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            render.resolve_runtime_paths(args)

    def test_roi_must_be_explicit(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            render.parse_args(self.argv[:-2])

    def test_roi_requires_finite_nonzero_normalized_polygon(self):
        for invalid in ('[[0,0],[1,0]]', '[[0,0],[0.5,0],[1,0]]',
                        '[[0,0],[2,0],[1,1]]', '[[0,0],[NaN,0],[1,1]]'):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                render.parse_roi(invalid)

    def test_pohang_roi_is_only_enabled_by_its_named_preset(self):
        args = render.parse_args(self.argv[:-1] + ['pohang-road'])
        self.assertEqual(args.roi, render.POHANG_ROAD_ROI)

    def test_source_cannot_be_overwritten_even_with_overwrite(self):
        args = render.parse_args(self.argv + ['--output', str(self.source), '--overwrite'])
        with self.assertRaisesRegex(ValueError, 'source video or model'):
            render.resolve_runtime_paths(args)

    def test_existing_sidecar_requires_overwrite_but_check_only_is_read_only(self):
        args = render.parse_args(self.argv)
        args.output.with_suffix('.manifest.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            render.resolve_runtime_paths(args)
        args.check_only = True
        render.resolve_runtime_paths(args)
        self.assertFalse(args.output.exists())

    def test_fdms_root_and_installed_ffmpeg_are_portable(self):
        args = render.parse_args(self.argv)
        args.backend_root = None
        args.fdms_root = self.root / 'fdms'
        args.ffmpeg = None
        module = types.ModuleType('imageio_ffmpeg')
        module.get_ffmpeg_exe = lambda: str(self.ffmpeg)
        with patch.dict(sys.modules, {'imageio_ffmpeg': module}):
            self.assertEqual(render.resolve_runtime_paths(args)[2:], (self.backend, self.ffmpeg))

    def test_missing_backend_module_is_reported(self):
        args = render.parse_args(self.argv)
        (self.backend / 'app' / 'ai' / 'model.py').unlink()
        with self.assertRaisesRegex(ValueError, 'missing app/ai/model.py'):
            render.resolve_runtime_paths(args)


if __name__ == '__main__':
    unittest.main()
