"""Fictional video/labels test the evaluator; these are not basketball accuracy results."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import json
from pathlib import Path
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from benchmarking.data import (digest, empty_annotation, load_manifest, load_trace, prepare,
                               read_json, validate_annotation, write_json)
from benchmarking.evaluate import evaluate, match_passes, tutorial_pass_candidates, render_results
from benchmarking.review import create_server
from pass_and_interception_detector.pass_and_interception_detector import PassAndInterceptionDetector


def fixture(directory):
    root = Path(directory)
    video = root / 'fictional.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (96, 64))
    for index in range(20):
        writer.write(np.full((64, 96, 3), index * 10, np.uint8))
    writer.release()
    trace = root / 'fictional.analysis.jsonl'
    rows = []
    for index in range(20):
        owner = 1 if index < 10 else 2
        rows.append({'frame_index': index, 'timestamp_seconds': index / 10, 'scene_start': index == 0,
                     'players': [{'track_id': p, 'team_id': 1 if p < 3 else 2,
                                  'bbox': [p * 10, 10, p * 10 + 8, 50]} for p in (1, 2, 3)],
                     'methods': {method: {'owner': owner, 'state': 'controlled',
                                          'confidence': .9 if method == 'enhanced' else None}
                                 for method in ('baseline', 'temporal', 'enhanced')}})
    trace.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    write_json(root / 'fictional.summary.json', {'source_video': str(video), 'fps': 10., 'frame_count': 20})
    manifest_path = prepare(root / 'benchmark', [trace], ['fictional_game'])
    manifest = load_manifest(manifest_path)
    clip = manifest['clips'][0]
    annotation = empty_annotation(clip)
    annotation.update(status='reviewed', annotator='AUTOMATED TEST FIXTURE; not real ground truth',
                      events_reviewed=True,
                      players=[{'id': 'A1', 'team': 'A'}, {'id': 'A2', 'team': 'A'}],
                      track_mapping=[{'track_id': i, 'player_id': f'A{i}', 'start_frame': 0,
                                      'end_frame': 20} for i in (1, 2)],
                      possession=[{'start_frame': start, 'end_frame': end, 'owner': player,
                                   'state': 'controlled', 'visibility': visibility}
                                  for start, end, player, visibility in
                                  [(0, 10, 'A1', 'visible'), (10, 20, 'A2', 'occluded')]],
                      passes=[{'frame_index': 10, 'sender': 'A1', 'receiver': 'A2'}])
    return manifest_path, clip, rows, annotation


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path, self.clip, self.rows, self.annotation = fixture(self.temporary.name)

    def save(self, annotation=None):
        write_json(self.path.parent / self.clip['annotation'], annotation or self.annotation)

    def replace_trace(self, rows):
        path = self.path.parent / self.clip['trace']
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        manifest = read_json(self.path)
        self.clip['trace_sha256'] = digest(path)
        manifest['clips'][0] = self.clip
        self.annotation['trace_sha256'] = self.clip['trace_sha256']
        write_json(self.path, manifest)

    def test_preparation_freezes_trace_and_never_invents_labels(self):
        pending = read_json(self.path.parent / self.clip['annotation'])
        self.assertEqual(pending['possession'], [])
        self.assertEqual(pending['passes'], [])
        self.assertEqual(evaluate(self.path)['status'], 'awaiting_annotations')
        self.assertEqual(evaluate(self.path)['methods'], {})
        self.assertEqual(evaluate(self.path, 'test')['status'], 'no_clips_in_split')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            prepare(self.path.parent, ['unused'], ['unused'])

    def test_malformed_json_shapes_raise_validation_errors(self):
        for annotation in ([], None, {'players': [None]}, dict(self.annotation, players=[None]),
                           dict(self.annotation, possession=[[]]), dict(self.annotation, passes=[None])):
            with self.subTest(annotation=annotation), self.assertRaises(ValueError):
                validate_annotation(annotation, self.clip, self.rows)

    def test_non_finite_trace_timestamp_is_rejected(self):
        for timestamp in (float('nan'), float('inf'), True, None):
            rows = deepcopy(self.rows)
            rows[1]['timestamp_seconds'] = timestamp
            self.replace_trace(rows)
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                load_trace(self.path.parent / self.clip['trace'], self.clip)

    def test_result_tables_preserve_provenance_and_undefined_scores(self):
        self.save()
        text = render_results(evaluate(self.path))
        self.assertIn('AUTOMATED TEST FIXTURE; not real ground truth', text)
        self.assertIn('| enhanced |', text)
        self.annotation['events_reviewed'] = False
        self.save()
        self.assertIn('N/A', render_results(evaluate(self.path)))

    def test_switch_metric_ignores_scene_boundaries_but_counts_spurious_switches(self):
        self.annotation['possession'] = [dict(self.annotation['possession'][0], end_frame=20)]
        self.annotation['passes'] = []
        for row in self.rows:
            row['methods']['enhanced']['owner'] = 1 if row['frame_index'] < 10 else 2
        self.replace_trace(self.rows)
        self.save()
        self.assertEqual(evaluate(self.path)['methods']['enhanced']['unsupported_direct_switches'], 1)
        self.rows[10]['scene_start'] = True
        self.replace_trace(self.rows)
        self.save()
        self.assertEqual(evaluate(self.path)['methods']['enhanced']['unsupported_direct_switches'], 0)

    def test_all_three_methods_score_perfectly_on_fictional_correct_predictions(self):
        self.save()
        result = evaluate(self.path)
        for method in ('baseline', 'temporal', 'enhanced'):
            score = result['methods'][method]
            self.assertEqual(score['accuracy'], 1)
            self.assertEqual(score['macro_f1'], 1)
            self.assertEqual(score['passes']['true_positive'], 1)
            self.assertEqual(score['passes']['f1'], 1)
            self.assertEqual(score['unsupported_direct_switches'], 0)
        self.assertEqual(result['clips'][0]['methods']['enhanced']['by_ball_visibility']['occluded']['accuracy'], 1)

    def test_abstention_cannot_improve_controlled_accuracy_by_hiding_frames(self):
        for row in self.rows[:10]:
            row['methods']['enhanced'].update(owner=-1, state='unknown', confidence=None)
        self.replace_trace(self.rows)
        self.save()
        score = evaluate(self.path)['methods']['enhanced']
        self.assertEqual(score['controlled_accuracy'], .5)
        self.assertEqual(score['controlled_coverage'], .5)
        self.assertEqual(score['accuracy_when_controlled_and_assigned'], 1)

    def test_unmapped_predictions_are_errors_including_on_unknown_truth(self):
        self.annotation['track_mapping'] = self.annotation['track_mapping'][:1]
        self.annotation['possession'][1].update(state='unknown', owner=None)
        self.save()
        score = evaluate(self.path)['methods']['baseline']
        self.assertEqual(score['accuracy'], .5)
        self.assertEqual(score['unmapped_predictions'], 10)
        self.assertEqual(score['prediction_coverage'], 1)
        self.assertEqual(score['passes']['false_positive'], 1)

    def test_uncertainty_and_airborne_states_are_separate_from_player_accuracy(self):
        self.annotation['possession'][0].update(state='unknown', owner=None)
        self.annotation['possession'][1].update(state='airborne', owner=None)
        self.annotation['events_reviewed'] = False
        for row in self.rows:
            row['methods']['enhanced'].update(owner=-1, confidence=None,
                state='unknown' if row['frame_index'] < 10 else 'unassigned')
        self.replace_trace(self.rows)
        self.save()
        score = evaluate(self.path)['methods']['enhanced']
        self.assertEqual(score['accuracy'], 1)
        self.assertEqual(score['prediction_coverage'], 0)
        self.assertIsNone(score['controlled_accuracy'])
        self.assertIsNone(score['controlled_coverage'])
        self.assertIsNone(score['passes'])

    def test_track_fragmentation_is_not_a_true_player_switch_or_completed_pass(self):
        self.annotation['possession'][1]['owner'] = 'A1'
        self.annotation['track_mapping'][0]['end_frame'] = 10
        self.annotation['track_mapping'][1].update(player_id='A1', start_frame=10)
        self.annotation['passes'] = []
        self.save()
        score = evaluate(self.path)['methods']['baseline']
        self.assertEqual(score['accuracy'], 1)
        self.assertEqual(score['unsupported_direct_switches'], 0)
        self.assertEqual(score['passes']['false_positive'], 1)

    def test_partial_drafts_are_explicit_and_prohibited_on_test_split(self):
        self.annotation.update(status='draft', events_reviewed=False)
        self.annotation['possession'] = self.annotation['possession'][:1]
        self.save()
        self.assertEqual(evaluate(self.path)['methods'], {})
        draft = evaluate(self.path, allow_draft=True)
        self.assertEqual(draft['status'], 'draft_development_only')
        self.assertEqual(draft['clips'][0]['label_coverage'], .5)
        self.assertIsNone(draft['methods']['baseline']['passes'])
        with self.assertRaisesRegex(ValueError, 'only on development'):
            evaluate(self.path, 'test', allow_draft=True)

    def test_review_requires_complete_nonoverlapping_intervals_and_named_provenance(self):
        cases = []
        annotation = deepcopy(self.annotation)
        annotation['possession'][0]['end_frame'] = 9
        cases.append(annotation)
        annotation = deepcopy(self.annotation)
        annotation['possession'][0]['end_frame'] = 11
        cases.append(annotation)
        annotation = deepcopy(self.annotation)
        annotation['annotator'] = ''
        cases.append(annotation)
        annotation = deepcopy(self.annotation)
        annotation['possession'][0]['end_frame'] = 20.5
        cases.append(annotation)
        for annotation in cases:
            with self.subTest(annotation=annotation):
                with self.assertRaises(ValueError):
                    validate_annotation(annotation, self.clip, self.rows)

    def test_identity_mapping_rejects_overlap_nonexistent_tracks_and_unknown_people(self):
        for change in ({'track_id': 100}, {'player_id': 'missing'}, {'player_id': 'A2'}):
            annotation = deepcopy(self.annotation)
            annotation['track_mapping'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_annotation(annotation, self.clip, self.rows)

    def test_file_changes_and_game_leakage_are_detected(self):
        manifest = read_json(self.path)
        duplicate = dict(self.clip, id='other_clip', split='test')
        manifest['clips'].append(duplicate)
        write_json(self.path, manifest)
        with self.assertRaisesRegex(ValueError, 'Game leakage'):
            load_manifest(self.path, verify=False)
        manifest['clips'][-1]['game_id'] = 'different_claimed_game'
        write_json(self.path, manifest)
        with self.assertRaisesRegex(ValueError, 'Source video leakage'):
            load_manifest(self.path, verify=False)
        manifest['clips'].pop()
        write_json(self.path, manifest)
        with (self.path.parent / self.clip['trace']).open('a', encoding='utf-8') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'changed after preparation'):
            load_manifest(self.path)

    def test_prepare_mixed_split_checks_test_game_names_and_duplicate_sources_before_writing(self):
        root = Path(self.temporary.name)
        trace = root / 'fictional.analysis.jsonl'
        destination = root / 'rejected_mixed'
        with self.assertRaisesRegex(ValueError, 'test game must match'):
            prepare(destination, [trace], ['game_a'], test_games=['typo'])
        self.assertFalse(destination.exists())
        with self.assertRaisesRegex(ValueError, 'Source video leakage'):
            prepare(destination, [trace, trace], ['game_a', 'game_b'], test_games=['game_b'])
        self.assertFalse(destination.exists())
        path = prepare(root / 'accepted_test', [trace, trace], ['game_a', 'game_a'], test_games=['game_a'])
        self.assertEqual([c['split'] for c in load_manifest(path)['clips']], ['test', 'test'])

    def test_trace_timestamp_or_owner_mismatch_is_rejected(self):
        for key in ('timestamp', 'owner'):
            rows = deepcopy(self.rows)
            if key == 'timestamp':
                rows[1]['timestamp_seconds'] = 5
            else:
                rows[1]['methods']['baseline']['owner'] = 999
            self.replace_trace(rows)
            with self.assertRaises(ValueError):
                load_trace(self.path.parent / self.clip['trace'], self.clip)

    def test_pass_matching_is_one_to_one_with_exact_ordered_identities(self):
        truth = [{'frame_index': 30, 'sender': 'A1', 'receiver': 'A2'}]
        duplicate = [{'frame_index': 45, 'sender': 'A1', 'receiver': 'A2'}] * 2
        score = match_passes(duplicate, truth, 30)
        self.assertEqual((score['true_positive'], score['false_positive']), (1, 1))
        duplicate[0] = dict(duplicate[0], frame_index=46)
        self.assertEqual(match_passes(duplicate[:1], truth, 30)['true_positive'], 0)
        wrong_pair = [dict(truth[0], sender='A2', receiver='A1')]
        self.assertEqual(match_passes(wrong_pair, truth, 30)['true_positive'], 0)

    def test_pass_matching_uses_augmenting_paths_instead_of_losing_valid_matches(self):
        events = lambda frames: [{'frame_index': f, 'sender': 'A1', 'receiver': 'A2'} for f in frames]
        score = match_passes(events([4, 0]), events([3, 6]), 1, tolerance_seconds=3)
        self.assertEqual(score['true_positive'], 2)

    def test_candidate_export_matches_the_original_tutorial_counter_even_across_missing_frames(self):
        owners = [1, -1, -1, 2, 2, 1, -1, 3]
        rows = deepcopy(self.rows[:len(owners)])
        for row, owner in zip(rows, owners):
            row['methods']['baseline']['owner'] = owner
        expected = PassAndInterceptionDetector().detect_passes(owners, [{1: 1, 2: 1, 3: 2}] * len(owners))
        actual = tutorial_pass_candidates(rows, 'baseline')
        self.assertEqual([event['frame_index'] for event in actual], [i for i, value in enumerate(expected) if value != -1])
        self.assertTrue(all(event['confidence'] is None for event in actual))


class ReviewServerTests(unittest.TestCase):
    def test_loading_during_a_save_keeps_labels_and_revision_from_the_same_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path, clip, _, annotation = fixture(directory)
            annotation_path = path.parent / clip['annotation']
            initial_revision = digest(annotation_path)
            server = create_server(path, port=0)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            read_started, release_read = Event(), Event()

            def paused_read(target):
                value = read_json(target)
                if Path(target) == annotation_path and not read_started.is_set():
                    read_started.set()
                    release_read.wait(timeout=5)
                return value

            def get_clip():
                with urlopen(base + '/api/clip?id=clip_01', timeout=10) as response:
                    return json.load(response)

            def save():
                request = Request(base + '/api/annotation?id=clip_01',
                    data=json.dumps({'revision': initial_revision, 'annotation': annotation}).encode('utf-8'),
                    headers={'Content-Type': 'application/json'})
                with urlopen(request, timeout=10) as response:
                    return json.load(response)

            try:
                with patch('benchmarking.review.read_json', side_effect=paused_read):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        reading = pool.submit(get_clip)
                        self.assertTrue(read_started.wait(timeout=5))
                        saving = pool.submit(save)
                        try:
                            saving.result(timeout=.2)
                        except FutureTimeout:
                            pass
                        finally:
                            release_read.set()
                        snapshot = reading.result(timeout=10)
                        self.assertTrue(saving.result(timeout=10)['saved'])
                self.assertEqual(snapshot['annotation']['status'], 'draft')
                self.assertEqual(snapshot['revision'], initial_revision,
                                 'Old labels were returned with a newer revision, allowing lost edits.')
            finally:
                release_read.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_malformed_save_returns_json_error_and_preserves_saved_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path, clip, _, _ = fixture(directory)
            server = create_server(path, port=0)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            before = digest(path.parent / clip['annotation'])
            try:
                for content in ([], None, {'annotation': []}, {'annotation': {'players': [None]}}):
                    request = Request(base + '/api/annotation?id=clip_01',
                                      data=json.dumps(content).encode('utf-8'),
                                      headers={'Content-Type': 'application/json'})
                    with self.subTest(content=content), self.assertRaises(HTTPError) as error:
                        urlopen(request, timeout=5)
                    self.assertEqual(error.exception.code, 400)
                    self.assertIn('error', json.load(error.exception))
                    self.assertEqual(digest(path.parent / clip['annotation']), before)
                with urlopen(base + '/api/manifest', timeout=5) as response:
                    self.assertEqual(len(json.load(response)['clips']), 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_frame_review_saving_backups_conflicts_and_origin_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path, clip, _, annotation = fixture(directory)
            server = create_server(path, port=0)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(base + '/api/clip?id=clip_01') as response:
                    content = json.load(response)
                self.assertNotIn('methods', content)
                self.assertNotIn('methods', content['players_by_frame'][0][0])
                with urlopen(base + '/api/frame?id=clip_01&index=19') as response:
                    frame = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(frame.shape, (64, 96, 3))
                body = json.dumps({'revision': content['revision'], 'annotation': annotation}).encode('utf-8')
                request = Request(base + '/api/annotation?id=clip_01', data=body,
                                  headers={'Content-Type': 'application/json'})
                with urlopen(request) as response:
                    self.assertTrue(json.load(response)['saved'])
                self.assertEqual(read_json(path.parent / clip['annotation']), annotation)
                self.assertEqual(read_json((path.parent / clip['annotation']).with_suffix('.previous.json'))['status'], 'draft')
                with self.assertRaises(HTTPError) as conflict:
                    urlopen(request)
                self.assertEqual(conflict.exception.code, 409)
                malicious = Request(base + '/api/annotation?id=clip_01', data=body,
                                    headers={'Content-Type': 'application/json', 'Origin': 'http://external.invalid'})
                with self.assertRaises(HTTPError) as forbidden:
                    urlopen(malicious)
                self.assertEqual(forbidden.exception.code, 400)
                with self.assertRaises(HTTPError):
                    urlopen(base + '/api/frame?id=clip_01&index=20')
                with self.assertRaises(HTTPError):
                    urlopen(base + '/api/frame?id=../../unlisted&index=0')
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
