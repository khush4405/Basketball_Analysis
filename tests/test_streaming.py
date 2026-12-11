import json
from pathlib import Path
import tempfile
import subprocess
import unittest

import cv2
import numpy as np

from ball_aquisition.temporal_possession import TemporalPossessionDetector
from stream_video import MotionFilter, VideoEncoder, sample_plan, transfer_audio


class StreamingTests(unittest.TestCase):
    def test_sample_timestamps_preserve_fractional_source_rate_and_full_duration(self):
        plan = sample_plan(60000 / 1001, 54948, 15)
        self.assertEqual(plan['stride'], 4)
        self.assertEqual(plan['analysis_frames'], 13737)
        self.assertAlmostEqual(plan['analysis_frames'] / plan['fps'], plan['source_duration_seconds'])
        self.assertAlmostEqual((plan['analysis_frames'] - 1) / plan['fps'], 54944 / (60000 / 1001))
        self.assertEqual(sample_plan(30, 31, 15)['analysis_frames'], 16)
        for fps in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                sample_plan(30, 100, fps)

    def test_incremental_possession_matches_existing_api_across_gaps_switches_and_cuts(self):
        player = {1: {'bbox': [0, 0, 100, 100]}, 2: {'bbox': [200, 0, 300, 100]}}
        ball = lambda x: {1: {'bbox': [x, 40, x + 10, 50], 'observed': True, 'confidence': .9}}
        balls = [ball(40)] * 8 + [{}] * 4 + [ball(240)] * 8 + [{}] * 10
        players = [player] * len(balls)
        cuts = {0, 16}
        detector = TemporalPossessionDetector()
        expected = detector.detect(players, balls, 30, cuts)
        observed = list(detector.iter_detect(((p, b, i in cuts) for i, (p, b)
                                              in enumerate(zip(players, balls))), 30))
        self.assertEqual(observed, expected)
        # No evidence is consumed eagerly; only the current frame is requested.
        consumed = []
        def source():
            for i in range(1000000):
                consumed.append(i)
                yield player, ball(40), i == 0
        iterator = detector.iter_detect(source(), 30)
        next(iterator)
        self.assertEqual(consumed, [0])
        iterator.close()

    def test_motion_gate_uses_source_frame_gaps_and_clears_at_camera_cut(self):
        gate = MotionFilter()
        ball = lambda x: {'bbox': [x, 0, x + 10, 10], 'observed': True, 'confidence': .9}
        self.assertIsNotNone(gate.update(ball(0), 0))
        self.assertIsNotNone(gate.update(ball(80), 4))
        self.assertIsNone(gate.update(ball(400), 8))
        self.assertIsNotNone(gate.update(ball(400), 8, scene_start=True))
        self.assertIsNone(gate.update(None, 12))

    def test_h264_stream_encoder_and_optional_audio_packaging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial, final = root / 'partial.mp4', root / 'final.mp4'
            encoder = VideoEncoder(partial, 96, 64, 15)
            for index in range(9):
                encoder.write(np.full((64, 96, 3), index * 20, np.uint8))
            encoder.close()
            # Source has no audio; optional audio mapping must still produce a valid video.
            transfer_audio(partial, partial, final, root / 'audio.log')
            cap = cv2.VideoCapture(str(final))
            count = 0
            try:
                self.assertTrue(cap.isOpened())
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 15)
                while True:
                    ok, _ = cap.read()
                    if not ok:
                        break
                    count += 1
            finally:
                cap.release()
            self.assertEqual(count, 9)

    def test_shorter_audio_does_not_remove_final_video_frames(self):
        import imageio_ffmpeg
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            silent, source, output = root / 'silent.mp4', root / 'short_audio.mp4', root / 'final.mp4'
            encoder = VideoEncoder(silent, 96, 64, 15)
            for index in range(30):
                encoder.write(np.full((64, 96, 3), index * 5, np.uint8))
            encoder.close()
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                '-i', str(silent), '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo:d=0.5',
                '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', str(source)], check=True)
            transfer_audio(silent, source, output, root / 'audio.log')
            capture = cv2.VideoCapture(str(output))
            count = 0
            try:
                while True:
                    ok, _ = capture.read()
                    if not ok:
                        break
                    count += 1
            finally:
                capture.release()
            self.assertEqual(count, 30)


if __name__ == '__main__':
    unittest.main()
