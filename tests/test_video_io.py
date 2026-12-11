"""Regression checks for tutorial video plumbing, without downloading models."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from drawers import PassInterceptionDrawer, TeamBallControlDrawer
from utils import read_video, save_video


class VideoIOTests(unittest.TestCase):
    def test_overlays_preserve_first_frame_and_alignment(self):
        frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(3)]
        assignments = [{1: 1}, {1: 1}, {2: 2}]
        owners = [1, 1, 2]
        output = TeamBallControlDrawer().draw(frames, assignments, owners)
        output = PassInterceptionDrawer().draw(output, [-1, -1, -1], [-1, -1, 2])
        self.assertEqual(len(output), len(frames))
        self.assertTrue(np.any(output[0]))

    def test_frame_limit_and_roundtrip_fps(self):
        frames = [np.full((64, 96, 3), value, np.uint8) for value in (0, 60, 120)]
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'clip.mp4')
            save_video(frames, path, fps=25)
            self.assertEqual(len(read_video(path, max_frames=2)), 2)
            self.assertEqual(len(read_video(path)), 3)
            cap = cv2.VideoCapture(path)
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 25, places=2)
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
            finally:
                cap.release()

    def test_bad_input_has_clear_error(self):
        with self.assertRaises(ValueError):
            read_video('this-video-does-not-exist.mp4')

    def test_empty_output_is_rejected(self):
        with self.assertRaises(ValueError):
            save_video([], 'unused.mp4')


if __name__ == '__main__':
    unittest.main()
