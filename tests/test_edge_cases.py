from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np
import torch
from ultralytics.engine.results import Keypoints

from drawers import CourtKeypointDrawer
from tactical_view_converter import TacticalViewConverter
from utils import read_stub, save_stub, read_video, save_video


class MissingCourtTests(unittest.TestCase):
    def test_empty_court_detections_preserve_alignment_without_projection(self):
        empty = Keypoints(torch.empty((0, 18, 3)), orig_shape=(720, 1280))
        converter = TacticalViewConverter('unused.png')
        validated = converter.validate_keypoints([empty, empty])
        projected = converter.transform_players_to_tactical_view(validated,
            [{1: {'bbox': [1, 1, 10, 20]}}, {}])
        self.assertEqual(projected, [{}, {}])
        frames = [np.zeros((360, 640, 3), np.uint8) for _ in range(2)]
        output = CourtKeypointDrawer().draw(frames, validated)
        self.assertEqual(len(output), 2)
        self.assertFalse(np.any(output[0]))


class CacheRecoveryTests(unittest.TestCase):
    def test_truncated_cache_is_a_cache_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'incomplete.pkl'
            path.write_bytes(b'\x80\x04')
            self.assertIsNone(read_stub(True, str(path)))

    def test_invalid_cache_is_a_cache_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.pkl'
            path.write_bytes(b'not a pickle')
            self.assertIsNone(read_stub(True, str(path)))

    def test_none_path_disables_saving(self):
        save_stub(None, {'test': 1})

    def test_failed_serialization_preserves_previous_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'cache.pkl')
            save_stub(path, {'original': 1})
            with self.assertRaises((pickle.PicklingError, AttributeError)):
                save_stub(path, lambda: None)
            self.assertEqual(read_stub(True, path), {'original': 1})


class VideoFormatsTests(unittest.TestCase):
    def test_avi_writer_roundtrip_preserves_frame_rate_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'clip.avi')
            frames = [np.full((64, 96, 3), level, np.uint8) for level in (0, 90, 180)]
            save_video(frames, path, fps=60)
            self.assertEqual(len(read_video(path)), 3)
            import cv2
            cap = cv2.VideoCapture(path)
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 60, places=2)
            finally:
                cap.release()


if __name__ == '__main__':
    unittest.main()
