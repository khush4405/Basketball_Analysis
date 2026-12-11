import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ball_aquisition.temporal_possession import PossessionConfig, prediction
from utils.analysis_report import detect_scene_cuts, write_analysis_report


class AnalysisReportTests(unittest.TestCase):
    def test_hard_cut_is_detected_but_identical_frames_are_not(self):
        black = np.zeros((60, 100, 3), np.uint8)
        white = np.full_like(black, 255)
        self.assertEqual(detect_scene_cuts([black, black, white, white]), [0, 2])
        self.assertEqual(detect_scene_cuts([]), [])

    def test_reports_are_timestamped_aligned_and_explicitly_unlabelled(self):
        empty = [{}, {}]
        rows = {'baseline': [prediction(), prediction(1, 'controlled')]}
        with tempfile.TemporaryDirectory() as directory:
            trace, summary = write_analysis_report(Path(directory) / 'result.mp4', 'input.mp4', 25,
                empty, empty, empty, empty, empty, rows, 'baseline', [0], PossessionConfig(), {})
            records = [json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]['timestamp_seconds'], .04)
            content = json.loads(summary.read_text(encoding='utf-8'))
            self.assertEqual(content['methods']['baseline']['prediction_coverage'], .5)
            self.assertIn('not accuracy', content['evaluation_status'])

    def test_misaligned_data_is_not_silently_truncated(self):
        with self.assertRaises(ValueError):
            write_analysis_report('unused.mp4', 'input.mp4', 30, [{}], [], [], [], [], {},
                                  'baseline', [], PossessionConfig(), {})


if __name__ == '__main__':
    unittest.main()
