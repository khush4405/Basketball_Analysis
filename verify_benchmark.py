"""Integration checks for real review frames and explicitly fictional scoring data."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
import subprocess
import sys
from threading import Thread
import time
from urllib.request import urlopen

import cv2
import numpy as np

from benchmarking.data import digest, load_manifest, read_json, write_json
from benchmarking.evaluate import match_passes
from benchmarking.review import create_server

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output_videos' / ('benchmark_verification_' + datetime.now(
    timezone(timedelta(hours=5, minutes=30))).strftime('%Y%m%d_%H%M%S'))
CHECKS = []


def check(name, action):
    start = time.monotonic()
    failure = None
    details = None
    try:
        details = action()
    except Exception as error:
        failure = f'{type(error).__name__}: {error}'
    CHECKS.append({'name': name, 'status': 'FAIL' if failure else 'PASS',
                   'seconds': time.monotonic() - start, 'failure': failure, 'details': details})
    write_json(OUT / 'results.json', {'checks': CHECKS,
               'note': 'Fictional scores validate software only. Real annotations are never altered.'})
    print(f"{CHECKS[-1]['status']} {name} ({CHECKS[-1]['seconds']:.1f}s)", flush=True)


def cli(name, arguments, expected_status=None, expected_error=None):
    result = subprocess.run([sys.executable, '-m', 'benchmarking', *arguments],
                            cwd=ROOT, text=True, capture_output=True, timeout=60)
    (OUT / f'{name}.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    if expected_error:
        assert result.returncode == 2 and expected_error in result.stderr, result.stderr
    else:
        assert result.returncode == 0, result.stderr
        report = read_json(arguments[arguments.index('--output') + 1])
        assert report['status'] == expected_status, report['status']
        if expected_status in ('awaiting_annotations', 'no_clips_in_split'):
            assert not report['methods'], 'Unreviewed footage was given accuracy scores'
        else:
            assert all(s['accuracy'] == 1 and s['passes']['f1'] == 1 for s in report['methods'].values())
        return {'status': report['status'], 'output': arguments[arguments.index('--output') + 1]}


def real_frames():
    path = ROOT / 'benchmarks/pilot/manifest.json'
    manifest = load_manifest(path)
    server = create_server(path, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    checked = 0
    try:
        for clip in manifest['clips']:
            # Decode source sequentially, independently of the server's seeking decoder.
            capture = cv2.VideoCapture(str(path.parent / clip['video']))
            try:
                for index in range(clip['frame_count']):
                    ok, original = capture.read()
                    assert ok, (clip['id'], index)
                    with urlopen(f"{base}/api/frame?id={clip['id']}&index={index}", timeout=10) as response:
                        reviewed = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
                    assert reviewed is not None and reviewed.shape == original.shape
                    # JPEG is lossy; compare with independent encoding at the server's quality.
                    _, encoded = cv2.imencode('.jpg', original, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    expected = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    assert np.array_equal(reviewed, expected), f"Wrong displayed frame: {clip['id']}:{index}"
                    checked += 1
            finally:
                capture.release()
        requests = [(clip['id'], index) for clip in manifest['clips']
                    for index in (0, clip['frame_count'] // 2, clip['frame_count'] - 1)] * 3

        def fetch(item):
            identity, frame = item
            with urlopen(f'{base}/api/frame?id={identity}&index={frame}', timeout=15) as response:
                assert response.headers['Content-Type'] == 'image/jpeg'
                assert cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR) is not None

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, requests))
        return {'exact_frame_checks': checked, 'concurrent_frame_requests': len(requests)}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def matching_oracle():
    generator = random.Random(20261029)
    for _ in range(100):
        predictions = [{'frame_index': generator.randrange(20), 'sender': generator.choice(('A', 'B')),
                        'receiver': 'C'} for _ in range(generator.randrange(7))]
        truth = [{'frame_index': generator.randrange(20), 'sender': generator.choice(('A', 'B')),
                  'receiver': 'C'} for _ in range(generator.randrange(7))]

        def exhaustive(index, used):
            if index == len(predictions):
                return 0
            best = exhaustive(index + 1, used)
            prediction = predictions[index]
            for target, event in enumerate(truth):
                if (target not in used and prediction['sender'] == event['sender']
                        and abs(prediction['frame_index'] - event['frame_index']) <= 5):
                    best = max(best, 1 + exhaustive(index + 1, used | {target}))
            return best

        expected = exhaustive(0, set())
        result = match_passes(predictions, truth, fps=10)
        assert result['true_positive'] == expected, (predictions, truth, result, expected)
    return {'randomized_exhaustive_comparisons': 100}


def main():
    OUT.mkdir(parents=True)
    print(f'Artifacts: {OUT}', flush=True)
    real_path = ROOT / 'benchmarks/pilot/manifest.json'
    manifest = load_manifest(real_path)
    protected = [real_path] + [real_path.parent / clip[key] for clip in manifest['clips']
                               for key in ('video', 'trace', 'summary', 'annotation')]
    before = {str(path): digest(path) for path in protected}
    check('real_development_cli', lambda: cli('real_development', ['evaluate', '--manifest', str(real_path),
          '--output', str(OUT / 'real_development.json')], expected_status='awaiting_annotations'))
    check('real_empty_test_split', lambda: cli('real_test', ['evaluate', '--manifest', str(real_path),
          '--split', 'test', '--output', str(OUT / 'real_test.json')], expected_status='no_clips_in_split'))
    check('draft_test_split_rejected', lambda: cli('draft_test_rejected', ['evaluate', '--manifest', str(real_path),
          '--split', 'test', '--allow-draft'], expected_error='only on development'))
    check('all_real_review_frames_and_concurrency', real_frames)
    check('pass_matching_against_exhaustive_oracle', matching_oracle)
    # Reuse the explicit unit-test fixture, never real annotations.
    sys.path.insert(0, str(ROOT / 'tests'))
    from test_benchmark import fixture
    source = OUT / 'FICTIONAL_ONLY'
    source.mkdir()
    path, clip, _, annotation = fixture(source)
    metadata = read_json(path)
    metadata['purpose'] = 'FICTIONAL SOFTWARE FIXTURE; generated video and labels, not research results.'
    write_json(path, metadata)
    write_json(path.parent / clip['annotation'], annotation)
    check('fictional_reviewed_cli_all_methods', lambda: cli('fictional_score', ['evaluate', '--manifest', str(path),
          '--output', str(OUT / 'FICTIONAL_results.json')], expected_status='reviewed'))
    malformed = OUT / 'invalid_manifest.json'
    malformed.write_text('[]', encoding='utf-8')
    check('malformed_manifest_cli', lambda: cli('invalid_manifest', ['evaluate', '--manifest', str(malformed)],
          expected_error='must contain an object'))

    def unchanged():
        assert before == {str(path): digest(path) for path in protected}, 'Real benchmark files changed'
        return {'protected_files': len(protected), 'all_unchanged': True}

    check('real_benchmark_and_source_files_unchanged', unchanged)
    lines = ['# Benchmark integration verification', '',
             'Fictional scores are software checks, not basketball accuracy results.', '',
             '| Check | Status | Seconds |', '|---|---|---:|']
    lines.extend(f"| {row['name']} | {row['status']} | {row['seconds']:.2f} |" for row in CHECKS)
    (OUT / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    failures = [row['name'] for row in CHECKS if row['status'] != 'PASS']
    print(f'FINISHED: {len(CHECKS)-len(failures)}/{len(CHECKS)} passed; failures: {failures}', flush=True)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
