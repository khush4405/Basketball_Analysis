from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Results

from trackers import BallTracker


def observation(x, confidence=0.9):
    return {1: {'bbox': [x, 10, x + 10, 20], 'confidence': confidence,
                'observed': True, 'source': 'detector'}}


class BallEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tracker = BallTracker.__new__(BallTracker)

    def test_detector_keeps_best_ball_confidence_and_ignores_other_classes(self):
        result = Results(np.zeros((100, 100, 3), np.uint8), path='', names={0: 'Ball', 1: 'Player'},
                         boxes=torch.tensor([[1, 2, 10, 12, .6, 0], [20, 22, 30, 32, .9, 0],
                                             [40, 42, 50, 52, .99, 1]], dtype=torch.float32))
        self.tracker.detect_frames = lambda frames: [result]
        frame = self.tracker.get_object_tracks([None])[0][1]
        self.assertAlmostEqual(frame['confidence'], .9, places=6)
        self.assertEqual(frame['bbox'], [20, 22, 30, 32])
        self.assertTrue(frame['observed'])

    def test_legacy_cache_does_not_invent_missing_confidence(self):
        self.tracker.detect_frames = lambda frames: []
        with patch('trackers.ball_tracker.read_stub', return_value=[observation(0)]), \
             patch.object(self.tracker, 'detect_frames', return_value=[]) as infer:
            self.tracker.get_object_tracks([None], read_from_stub=True)
            infer.assert_called_once()

    def test_current_cache_reuses_confidence_without_model_inference(self):
        cache = {'schema_version': BallTracker.CACHE_SCHEMA, 'tracks': [observation(0)]}
        with patch('trackers.ball_tracker.read_stub', return_value=cache):
            self.assertEqual(self.tracker.get_object_tracks([None], read_from_stub=True), cache['tracks'])

    def test_short_gap_is_interpolated_without_fabricated_confidence(self):
        original = [observation(0), {}, observation(20, .8)]
        snapshot = deepcopy(original)
        output = self.tracker.interpolate_ball_positions(original, max_gap_frames=1)
        self.assertEqual(output[1][1]['bbox'], [10, 10, 20, 20])
        self.assertFalse(output[1][1]['observed'])
        self.assertIsNone(output[1][1]['confidence'])
        self.assertEqual(output[2][1]['confidence'], .8)
        self.assertEqual(original, snapshot)

    def test_long_leading_and_trailing_gaps_stay_unknown(self):
        original = [{}, observation(0), {}, {}, observation(30), {}]
        output = self.tracker.interpolate_ball_positions(original, max_gap_frames=1)
        self.assertEqual([bool(f) for f in output], [False, True, False, False, True, False])

    def test_scene_cut_prevents_interpolation_and_resets_motion_filter(self):
        output = self.tracker.interpolate_ball_positions([observation(0), {}, observation(20)],
                                                         max_gap_frames=1, scene_cuts=[2])
        self.assertEqual(output[1], {})
        raw = [observation(0), observation(300)]
        self.assertEqual(self.tracker.remove_wrong_detections(deepcopy(raw))[1], {})
        self.assertEqual(self.tracker.remove_wrong_detections(raw, scene_cuts=[1])[1], observation(300))

    def test_baseline_keeps_legacy_backfill_and_long_gap_coordinates(self):
        output = self.tracker.interpolate_ball_positions([{}, observation(0), {}, {}, observation(30), {}])
        self.assertEqual([row[1]['bbox'][0] for row in output], [0, 0, 10, 20, 30, 30])

    def test_empty_and_all_missing_clips_do_not_create_nan_coordinates(self):
        for limit in (None, 3):
            self.assertEqual(self.tracker.interpolate_ball_positions([], max_gap_frames=limit), [])
            self.assertEqual(self.tracker.interpolate_ball_positions([{}, {}], max_gap_frames=limit), [{}, {}])


if __name__ == '__main__':
    unittest.main()
