import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from benchmarking.data import write_json
from export_predictions import export, render_frame
from verify_project import inspect_video


def fixture(root, fps=25, count=3):
    source = root / 'source.mp4'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), fps, (96, 64))
    for _ in range(count):
        writer.write(np.zeros((64, 96, 3), np.uint8))
    writer.release()
    rows = [{'frame_index': i, 'timestamp_seconds': i / fps, 'scene_start': i == 0,
             'players': [{'track_id': 1, 'team_id': 1, 'bbox': [4, 10, 40, 55]}],
             'ball_raw': None, 'ball_filtered': None, 'ball_display': None,
             'ball_baseline_processed': None,
             'methods': {name: {'owner': -1, 'state': 'unknown', 'confidence': None}
                         for name in ('baseline', 'temporal', 'enhanced')}} for i in range(count)]
    trace = root / 'result.analysis.jsonl'
    trace.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    write_json(root / 'result.summary.json', {'source_video': str(source), 'frame_count': count,
        'fps': fps, 'selected_method': 'enhanced', 'evaluation_status': 'not accuracy'})
    return source, trace, rows


class PredictionExportTests(unittest.TestCase):
    def test_video_and_images_keep_all_frames_and_explicit_prediction_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, trace, _ = fixture(root)
            before = source.read_bytes()
            video = export(trace, root / 'delivery', sample_seconds=.04)
            cap = cv2.VideoCapture(str(video))
            decoded = 0
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 25)
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape, (232, 96, 3))
                    decoded += 1
            finally:
                cap.release()
            self.assertEqual(decoded, 3)
            metadata = json.loads((video.parent / 'predicted_frame_labels.json').read_text())
            self.assertIn('not reviewed ground truth', metadata['label_source'])
            self.assertEqual([sample['frame_index'] for sample in metadata['samples']], [0, 1, 2])
            self.assertEqual(source.read_bytes(), before)
            for sample in metadata['samples']:
                self.assertIsNotNone(cv2.imread(str(video.parent / sample['image'])))
            with self.assertRaisesRegex(ValueError, 'already exists'):
                export(trace, root / 'delivery')

    def test_display_never_modifies_input_and_handles_narrow_portrait_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, rows = fixture(Path(directory))
            original = np.zeros((1080, 608, 3), np.uint8)
            rendered = render_frame(original, rows[0], 'enhanced', 25,
                                    ('white jerseys', 'black jerseys'), 'enhanced')
            self.assertEqual(rendered.shape, (1248, 608, 3))
            self.assertFalse(original.any())
            self.assertTrue(rendered.any())

    def test_invalid_interval_and_missing_source_fail_before_creating_output_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, trace, _ = fixture(root)
            for seconds in (0, -1, float('nan')):
                with self.subTest(seconds=seconds), self.assertRaises(ValueError):
                    export(trace, root / 'delivery', sample_seconds=seconds)
                self.assertFalse((root / 'delivery').exists())
            source.unlink()
            with self.assertRaises(ValueError):
                export(trace, root / 'delivery')
            self.assertFalse((root / 'delivery').exists())

    def test_verifier_uses_source_timebase_when_output_fps_is_rounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fps = 30000 / 1001
            source, trace, rows = fixture(root, fps=fps, count=253)
            output = root / 'result.mp4'
            output.write_bytes(source.read_bytes())
            real_capture = cv2.VideoCapture

            class SourceTimebase:
                def __init__(self):
                    self.cap = real_capture(str(source))

                def get(self, property_id):
                    return fps if property_id == cv2.CAP_PROP_FPS else self.cap.get(property_id)

                def release(self):
                    self.cap.release()

            def capture(path):
                return SourceTimebase() if Path(path) == source else real_capture(path)

            with patch('verify_project.cv2.VideoCapture', side_effect=capture):
                self.assertEqual(len(inspect_video(output, source, expected_frames=253)), len(rows))


if __name__ == '__main__':
    unittest.main()
