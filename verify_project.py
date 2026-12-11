"""Run local integration checks and save their logs, videos, and measured resource use."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output_videos' / ('verification_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
RESULTS = []


def save_report():
    report = {'created': OUT.name, 'python': sys.executable,
              'unit_test_count': max((row.get('test_count') or 0 for row in RESULTS), default=0),
              'cases': RESULTS,
              'limits': ['Software checks do not establish possession/pass accuracy.',
                         'GPU readings are total device memory, including other applications.',
                         'RAM peaks are sampled process-tree working set, not guaranteed instantaneous peaks.']}
    (OUT / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = ['# Local verification results', '',
             '| Check | Result | Seconds | Peak process RAM GiB | Peak total GPU MiB |',
             '|---|---|---:|---:|---:|']
    for row in RESULTS:
        lines.append(f"| {row['name']} | {row['status']} | {row['seconds']:.1f} | "
                     f"{row['peak_ram_gib']:.2f} | {row['peak_total_gpu_mib']} |")
        if row.get('failure'):
            lines.append(f"\nFailure in {row['name']}: {row['failure']}\n")
    lines += ['', 'Logs, test inputs, videos and frame reports are saved in this folder.', '',
              'These are software/reliability checks. Accuracy still requires labelled footage.',
              'Memory readings are sampled; GPU totals include other applications.']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def gpu_memory():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=5)
        return int(result.stdout.strip().splitlines()[0]) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return None


def run_case(name, command, check=None, expected_failure=None, timeout=300):
    print(f'START {name}', flush=True)
    log = OUT / (name + '.log')
    start = time.monotonic()
    peak_ram = peak_gpu = 0
    failure = None
    last_gpu = 0
    with log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        monitor = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                processes = [monitor] + monitor.children(recursive=True)
                ram = sum(p.memory_info().rss for p in processes if p.is_running())
                peak_ram = max(peak_ram, ram)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            now = time.monotonic()
            if now - last_gpu >= 2:
                peak_gpu = max(peak_gpu, gpu_memory() or 0)
                last_gpu = now
            if now - start > timeout or psutil.virtual_memory().available < 400 * 2**20:
                failure = 'Timed out' if now - start > timeout else 'Stopped to keep 400 MiB RAM available'
                for child in monitor.children(recursive=True):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                process.terminate()
                process.wait(timeout=20)
                break
            time.sleep(0.2)
    text = log.read_text(encoding='utf-8', errors='replace')
    if failure is None:
        try:
            if expected_failure:
                assert process.returncode != 0, 'Invalid input unexpectedly succeeded'
                assert expected_failure in text, f'Expected error message not found: {expected_failure}'
            else:
                assert process.returncode == 0, f'Exit {process.returncode}; see {log.name}'
                if check:
                    check()
        except Exception as error:
            failure = str(error)
    row = {'name': name, 'status': 'FAIL' if failure else 'PASS', 'exit_code': process.returncode,
           'seconds': time.monotonic() - start, 'peak_ram_gib': peak_ram / 2**30,
           'peak_total_gpu_mib': peak_gpu, 'command': [str(arg) for arg in command],
           'log': str(log.relative_to(ROOT)), 'failure': failure}
    if name.startswith('unit_tests'):
        match = re.search(r'Ran (\d+) tests?', text)
        row['test_count'] = int(match.group(1)) if match else None
    RESULTS.append(row)
    save_report()
    print(f"{row['status']} {name} ({row['seconds']:.1f}s, RAM {row['peak_ram_gib']:.2f} GiB)", flush=True)
    return row


def inspect_video(path, source, expected_frames=None, all_unknown=False):
    input_cap = cv2.VideoCapture(str(source))
    source_fps = input_cap.get(cv2.CAP_PROP_FPS)
    source_count = int(input_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    input_cap.release()
    expected = min(source_count, 120) if expected_frames is None else expected_frames
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), 'Output video cannot be opened'
    fps = cap.get(cv2.CAP_PROP_FPS)
    decoded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if decoded == min(expected // 2, 60):
            cv2.imwrite(str(path.with_suffix('.preview.jpg')), frame)
        decoded += 1
    cap.release()
    assert decoded == expected, f'Frame mismatch: {decoded} vs {expected}'
    assert abs(fps - source_fps) < .01, f'FPS mismatch: {fps} vs {source_fps}'
    summary = json.loads(path.with_suffix('.summary.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in path.with_suffix('.analysis.jsonl').read_text(encoding='utf-8').splitlines()]
    assert summary['frame_count'] == decoded == len(rows), 'JSON/video frames misaligned'
    assert summary['fps'] == source_fps
    # Reports retain the original timebase (e.g. 30000/1001). MP4V may round the
    # output rate to 29.97, so using the encoded rate here falsely rejects valid traces.
    assert all(row['frame_index'] == i and abs(row['timestamp_seconds'] - i / source_fps) < 1e-6
               for i, row in enumerate(rows)), 'Wrong timestamps'
    for row in rows:
        assert set(row['methods']) == {'baseline', 'temporal', 'enhanced'}
        for method, prediction in row['methods'].items():
            assert prediction['owner'] == -1 or prediction['owner'] in {p['track_id'] for p in row['players']}
            if method == 'enhanced' and prediction['state'] == 'controlled':
                assert row['ball_filtered'] and row['ball_filtered']['observed'] is True
            if all_unknown:
                assert prediction['owner'] == -1, f'{method} invented an owner on blank footage'
        ball = row['ball_display']
        if ball and not ball.get('observed'):
            assert ball['confidence'] is None, 'Interpolated confidence was fabricated'
    assert 'not accuracy' in summary['evaluation_status']
    return rows


def fixture(name, fps, count, blank=False, repeat=False):
    path = OUT / (name + '.mp4')
    cap = cv2.VideoCapture(str(ROOT / 'input_videos/video_1.mp4'))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 720))
    assert writer.isOpened()
    for _ in range(count):
        if blank:
            frame = np.zeros((720, 1280, 3), np.uint8)
        else:
            ok, frame = cap.read()
            if not ok and repeat:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            assert ok
        writer.write(frame)
    writer.release()
    cap.release()
    return path


def pipeline_case(name, source, method='enhanced', extra=(), expected_frames=None, all_unknown=False):
    path = OUT / (name + '.mp4')
    jerseys = ('--team_2', 'red shirt') if Path(source).resolve() == ROOT / 'input_videos/video_3.mp4' else ()
    command = [sys.executable, str(ROOT / 'main.py'), str(source), '--method', method,
               '--max_frames', '120', '--output_video', str(path), *jerseys, *extra]
    return run_case(name, command, lambda: inspect_video(path, source, expected_frames, all_unknown))


def cache_recovery_case():
    # Damage only isolated copies, never the project's working caches.
    match = re.search(r'cache: (.+)', (OUT / 'video1_enhanced.log').read_text(encoding='utf-8'))
    source_cache = ROOT / match.group(1).strip()
    recovery_cache = OUT / 'recovery_cache'
    isolated = recovery_cache / source_cache.name
    shutil.copytree(source_cache, isolated, dirs_exist_ok=True)
    (isolated / 'player_track_stubs.pkl').write_bytes(b'not a pickle')
    (isolated / 'ball_track_stubs.pkl').write_bytes(b'\x80\x04')
    return pipeline_case('corrupt_cache_recovery', ROOT / 'input_videos/video_1.mp4',
                         extra=('--stub_path', str(recovery_cache),))


def launcher_case():
    return run_case('powershell_launcher',
        [r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe', '-NoProfile',
         '-File', str(ROOT / 'run_demo.ps1'), '-Method', 'enhanced'],
        lambda: inspect_video(ROOT / 'output_videos/enhanced_demo.mp4',
                              ROOT / 'input_videos/video_1.mp4', expected_frames=117))


def inspect_comparison_traces(folder):
    """All methods must share the same detections, IDs, and computed predictions."""
    folder = Path(folder)
    fields = ('frame_index', 'timestamp_seconds', 'scene_start', 'players', 'ball_raw',
              'ball_filtered', 'ball_baseline_processed', 'methods')
    for clip in (1, 2, 3):
        traces = [[json.loads(line) for line in (folder / f'video{clip}_{method}.analysis.jsonl')
                   .read_text(encoding='utf-8').splitlines()]
                  for method in ('baseline', 'temporal', 'enhanced')]
        reference = [{key: row[key] for key in fields} for row in traces[0]]
        assert all([{key: row[key] for key in fields} for row in trace] == reference
                   for trace in traces[1:]), f'Inputs/predictions differ between rendered modes on clip {clip}'
    golden = json.loads((ROOT / 'tests/fixtures/tutorial_baseline_reference.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (folder / 'video1_baseline.analysis.jsonl')
            .read_text(encoding='utf-8').splitlines()]
    assert [row['methods']['baseline']['owner'] for row in rows] == golden['owners'], 'Baseline owners changed'
    assert [row['ball_baseline_processed']['bbox'] for row in rows] == golden['boxes'], 'Baseline ball boxes changed'


def comparison_case():
    return run_case('shared_inputs_and_original_baseline', [sys.executable, '-c',
        f"from verify_project import inspect_comparison_traces; inspect_comparison_traces({str(OUT)!r}); "
        "print('Three clips share inputs across modes; 117 original baseline owners/boxes match.')"])


def boundary_cases():
    pipeline_case('single_frame_baseline', ROOT / 'input_videos/video_1.mp4', method='baseline',
                  extra=('--max_frames', '1'), expected_frames=1)
    pipeline_case('uneven_batch_gpu', ROOT / 'input_videos/video_1.mp4',
                  extra=('--max_frames', '5', '--batch_size', '2', '--fresh'), expected_frames=5)


def main():
    OUT.mkdir(parents=True)
    print(f'Artifacts: {OUT}', flush=True)
    run_case('environment', [sys.executable, '-c',
        "import torch; print(torch.__version__); assert torch.cuda.is_available(); "
        "print(torch.cuda.get_device_name(0)); x=torch.ones(8,device='cuda'); assert x.sum().item()==8"])
    run_case('dependencies', [sys.executable, '-m', 'pip', 'check'])
    run_case('unit_tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
    launcher_case()
    for clip in (1, 2, 3):
        for method in ('baseline', 'temporal', 'enhanced'):
            pipeline_case(f'video{clip}_{method}', ROOT / f'input_videos/video_{clip}.mp4', method,
                          extra=('--fresh',) if clip == 3 and method == 'baseline' else ())
    comparison_case()

    first = OUT / 'video3_enhanced.analysis.jsonl'
    original = hashlib.sha256(first.read_bytes()).hexdigest() if first.exists() else None
    pipeline_case('video3_cached_repeat', ROOT / 'input_videos/video_3.mp4')
    repeated = OUT / 'video3_cached_repeat.analysis.jsonl'
    if original and repeated.exists() and hashlib.sha256(repeated.read_bytes()).hexdigest() != original:
        RESULTS[-1]['status'] = 'FAIL'
        RESULTS[-1]['failure'] = 'Cached repeat changed the per-frame evidence or predictions'
        save_report()

    for fps in (25, 60):
        source = fixture(f'input_{fps}fps', fps, 30)
        pipeline_case(f'fps_{fps}', source, expected_frames=30)
    blank = fixture('input_blank', 30, 12, blank=True)
    for method in ('baseline', 'enhanced'):
        pipeline_case(f'blank_{method}', blank, method, expected_frames=12, all_unknown=True)
    long_input = fixture('input_long', 30, 900, repeat=True)
    pipeline_case('long_input_bounded', long_input, expected_frames=120)
    pipeline_case('cpu_smoke', ROOT / 'input_videos/video_1.mp4',
                  extra=('--device', 'cpu', '--max_frames', '6', '--fresh'), expected_frames=6)
    boundary_cases()
    pipeline_case('full_short_clip', ROOT / 'input_videos/video_3.mp4',
                  extra=('--max_frames', '0'), expected_frames=243)

    cache_recovery_case()

    prefix = [sys.executable, str(ROOT / 'main.py'), str(ROOT / 'input_videos/video_1.mp4')]
    for name, arguments, message in (
        ('negative_frame_limit', ['--max_frames', '-1'], '--max_frames must be'),
        ('zero_batch_size', ['--batch_size', '0'], '--batch_size must be'),
        ('invalid_method', ['--method', 'invalid'], 'invalid choice'),
    ):
        run_case(name, prefix + arguments, expected_failure=message)
    run_case('missing_video', [sys.executable, str(ROOT / 'main.py'), str(OUT / 'not_present.mp4')],
             expected_failure='Cannot read a valid frame rate')
    corrupt = OUT / 'corrupt.mp4'
    corrupt.write_bytes(b'this is not a video')
    run_case('corrupt_video', [sys.executable, str(ROOT / 'main.py'), str(corrupt)],
             expected_failure='Cannot read a valid frame rate')
    failed = [row['name'] for row in RESULTS if row['status'] == 'FAIL']
    print(f'FINISHED: {len(RESULTS) - len(failed)}/{len(RESULTS)} cases passed; failures: {failed}', flush=True)
    raise SystemExit(bool(failed))


if __name__ == '__main__':
    main()
