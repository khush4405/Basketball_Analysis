"""Bounded-memory sampled analysis for longer basketball broadcast videos.

Uses the tutorial's player/ball weights, ByteTrack, FashionCLIP and the shared
confidence-aware possession estimator. This separate mode does not replace the
frozen short-clip baseline or claim comparable accuracy at a different sample rate.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import psutil
import supervision as sv
import torch
from ultralytics import YOLO

from ball_aquisition.temporal_possession import PossessionConfig, TemporalPossessionDetector
from benchmarking.data import digest, read_json, require, write_json
from configs import PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH
from export_predictions import render_frame
from team_assigner import TeamAssigner
from utils.analysis_report import detect_scene_cuts


def sample_plan(source_fps, source_frames, sample_fps, max_source_frames=0):
    require(math.isfinite(source_fps) and 0 < source_fps < 1000, 'Invalid source FPS.')
    require(math.isfinite(sample_fps) and sample_fps > 0, 'Sample FPS must be positive.')
    require(isinstance(source_frames, int) and source_frames > 0, 'Source frame count must be positive.')
    require(isinstance(max_source_frames, int) and max_source_frames >= 0, 'Frame limit cannot be negative.')
    limit = min(source_frames, max_source_frames) if max_source_frames else source_frames
    stride = max(1, math.ceil(source_fps / sample_fps))
    return {'source_frames': limit, 'stride': stride, 'fps': source_fps / stride,
            'analysis_frames': math.ceil(limit / stride), 'source_duration_seconds': limit / source_fps}


class MotionFilter:
    """Tutorial motion gate in source-frame units; reset at a detected scene cut."""
    def __init__(self):
        self.last = None

    def update(self, observed, source_index, scene_start=False):
        if scene_start:
            self.last = None
        if observed is None:
            return None
        if self.last is not None:
            index, bbox = self.last
            distance = np.linalg.norm(np.asarray(observed['bbox'][:2]) - np.asarray(bbox[:2]))
            if distance > 25 * (source_index - index):
                return None
        self.last = source_index, observed['bbox']
        return observed


class VideoEncoder:
    def __init__(self, path, width, height, fps):
        import imageio_ffmpeg
        self.executable = imageio_ffmpeg.get_ffmpeg_exe()
        self.log = Path(path).with_suffix('.encoder.log').open('w', encoding='utf-8')
        command = [self.executable, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                   '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
                   '-r', f'{fps:.12f}', '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                   '-preset', 'veryfast', '-crf', '25', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)

    def write(self, frame):
        require(self.process.poll() is None, 'Video encoder stopped; inspect the encoder log.')
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        code = self.process.wait(timeout=120)
        self.log.close()
        require(code == 0, 'Video encoding failed; inspect the encoder log.')


def transfer_audio(silent_video, source, output, log_path):
    """Copy the encoded video and optionally the source audio into a final MP4."""
    import imageio_ffmpeg
    capture = cv2.VideoCapture(str(silent_video))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    require(fps > 0 and frames > 0, 'Encoded video has no valid duration.')
    duration = frames / fps
    with Path(log_path).open('w', encoding='utf-8') as stream:
        result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
            '-nostdin', '-n', '-i', str(silent_video), '-i', str(source), '-map', '0:v:0',
            '-map', '1:a:0?', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k',
            # -shortest can drop the final video frame when AAC ends slightly early.
            # Bound audio by the video duration without shortening the video stream.
            '-t', f'{duration:.12f}', '-movflags', '+faststart', str(output)], stdout=subprocess.DEVNULL,
            stderr=stream, timeout=180)
    require(result.returncode == 0, 'Final video/audio packaging failed; inspect audio log.')


def run(source, folder, sample_fps=15, max_source_frames=0, device='0', config_path=None,
        team_1='white shirt', team_2='blue shirt'):
    source, folder = Path(source).resolve(), Path(folder).resolve()
    require(source.is_file(), 'Input video is missing.')
    require(not folder.exists(), 'Output folder exists; choose a new folder to preserve results.')
    root = Path(__file__).resolve().parent
    settings = read_json(config_path or root / 'configs/analysis.json')
    config = PossessionConfig(**settings['possession'])
    capture = cv2.VideoCapture(str(source))
    require(capture.isOpened(), 'Could not open source video.')
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    source_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    plan = sample_plan(source_fps, source_count, sample_fps, max_source_frames)
    folder.mkdir(parents=True)
    (folder / 'frames').mkdir()
    torch.set_num_threads(4)
    cuda = device != 'cpu'
    require(not cuda or torch.cuda.is_available(), 'Requested CUDA is unavailable.')
    torch_device = 'cuda:' + device if cuda else 'cpu'
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(torch_device)
    player_model = YOLO(str(root / PLAYER_DETECTOR_PATH))
    ball_model = YOLO(str(root / BALL_DETECTOR_PATH))
    teams = TeamAssigner(team_1, team_2)
    teams.load_model()
    teams.model.to(torch_device)
    tracker = sv.ByteTrack(frame_rate=max(1, round(plan['fps'])))
    motion = MotionFilter()
    selected_frames = {round(seconds * plan['fps']) for seconds in
                       (min(60, plan['source_duration_seconds'] / 3),
                        plan['source_duration_seconds'] / 2,
                        max(0, plan['source_duration_seconds'] - 30))}
    selected_frames = {min(plan['analysis_frames'] - 1, max(0, value)) for value in selected_frames}
    current = {}
    cut_frames, samples = [], []
    namespace, next_identity = {}, 1
    scene_id = -1
    states = Counter()
    raw_count = filtered_count = frame_count = 0
    peak_ram = 0
    started = time.monotonic()
    process = psutil.Process()
    encoder = None
    trace_path = folder / 'analysis.jsonl'
    silent_video = folder / 'video.partial.mp4'
    write_json(folder / 'progress.json', {'status': 'starting', 'plan': plan})

    def evidence():
        nonlocal scene_id, next_identity, raw_count, filtered_count
        previous = None
        selected_index = 0
        for source_index in range(plan['source_frames']):
            ok, frame = capture.read()
            require(ok, f'Source decode stopped at frame {source_index}; incomplete output.')
            if source_index % plan['stride']:
                continue
            # Keep only a small thumbnail for cut comparison, not the previous HD frame.
            thumbnail = cv2.resize(frame, (128, 72))
            cut = previous is None or len(detect_scene_cuts([previous, thumbnail],
                    settings['scene_cut_pixel_threshold'], settings['scene_cut_histogram_threshold'])) > 1
            previous = thumbnail
            if cut:
                tracker.reset()
                teams.player_team_dict.clear()
                namespace.clear()
                scene_id += 1
                cut_frames.append(selected_index)
            if selected_index % 50 == 0:
                teams.player_team_dict.clear()
            detections = player_model.predict(frame, imgsz=640, conf=.5, device=device, half=cuda, verbose=False)[0]
            tracked = tracker.update_with_detections(sv.Detections.from_ultralytics(detections))
            player_class = {v: k for k, v in detections.names.items()}['Player']
            players, assignments = {}, {}
            for detection in tracked:
                if detection[3] != player_class:
                    continue
                local_id = int(detection[4])
                if local_id not in namespace:
                    namespace[local_id] = next_identity
                    next_identity += 1
                identity = namespace[local_id]
                bbox = detection[0].tolist()
                players[identity] = {'bbox': bbox}
                # Clip crops before reusing the tutorial classifier; invalid edge crops abstain.
                x1, y1, x2, y2 = bbox
                crop_box = [max(0, int(x1)), max(0, int(y1)), min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2))]
                assignments[identity] = (teams.get_player_team(frame, crop_box, identity)
                    if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1] else -1)
            result = ball_model.predict(frame, imgsz=640, conf=.5, device=device, half=cuda, verbose=False)[0]
            ball_class = {v: k for k, v in result.names.items()}['Ball']
            boxes = result.boxes
            observed = None
            if boxes is not None:
                for bbox, confidence, class_id in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()):
                    if int(class_id) == ball_class and (observed is None or confidence > observed['confidence']):
                        observed = {'bbox': bbox, 'confidence': confidence, 'observed': True, 'source': 'detector'}
            filtered = motion.update(observed, source_index, cut)
            raw_count += observed is not None
            filtered_count += filtered is not None
            row = {'schema_version': 2, 'frame_index': selected_index, 'source_frame_index': source_index,
                   'timestamp_seconds': source_index / source_fps, 'scene_start': cut, 'scene_id': scene_id,
                   'players': [{'track_id': identity, 'bbox': info['bbox'], 'team_id': assignments[identity]}
                               for identity, info in players.items()],
                   'ball_raw': observed, 'ball_filtered': filtered, 'ball_display': filtered,
                   'observation_source': 'sampled_source_frame', 'methods': {}}
            current.update(frame=frame, row=row)
            yield players, {1: filtered} if filtered else {}, cut
            selected_index += 1
            # Keep identity/classification maps bounded when old tracks disappear.
            active = {int(t.external_track_id) for t in tracker.tracked_tracks + tracker.lost_tracks}
            for identity in list(namespace):
                if identity not in active:
                    teams.player_team_dict.pop(namespace.pop(identity), None)

    try:
        with trace_path.open('w', encoding='utf-8') as stream:
            for prediction in TemporalPossessionDetector(config).iter_detect(evidence(), plan['fps']):
                row = current['row']
                row['methods']['enhanced'] = prediction
                rendered = render_frame(current['frame'], row, 'enhanced', plan['fps'],
                                        ('white jerseys', 'blue jerseys'), 'enhanced')
                if encoder is None:
                    encoder = VideoEncoder(silent_video, rendered.shape[1], rendered.shape[0], plan['fps'])
                encoder.write(rendered)
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                frame_count += 1
                states[prediction['state']] += 1
                if row['frame_index'] in selected_frames:
                    image_path = folder / 'frames' / f"frame_{row['frame_index']:06d}.jpg"
                    require(cv2.imwrite(str(image_path), rendered), 'Could not save representative frame.')
                    samples.append({'image': str(image_path.relative_to(folder)), 'frame_index': row['frame_index'],
                                    'source_frame_index': row['source_frame_index'], 'timestamp_seconds': row['timestamp_seconds'],
                                    'label_source': 'model_prediction'})
                if frame_count % 100 == 0:
                    stream.flush()
                    peak_ram = max(peak_ram, process.memory_info().rss)
                    require(psutil.virtual_memory().available >= 300 * 2**20,
                            'Stopped to avoid exhausting system RAM; partial results retained.')
                    elapsed = time.monotonic() - started
                    status = {'status': 'processing', 'frames_completed': frame_count,
                              'frames_total': plan['analysis_frames'], 'source_seconds': row['timestamp_seconds'],
                              'percent': 100 * frame_count / plan['analysis_frames'],
                              'elapsed_seconds': elapsed, 'processing_fps': frame_count / elapsed,
                              'peak_process_ram_gib': peak_ram / 2**30}
                    write_json(folder / 'progress.json', status)
                    print(f"{status['percent']:.1f}% | {frame_count}/{plan['analysis_frames']} frames | "
                          f"video {row['timestamp_seconds']:.1f}s | {frame_count / elapsed:.1f} analysis FPS | "
                          f"RAM {peak_ram / 2**30:.2f} GiB", flush=True)
        require(frame_count == plan['analysis_frames'], 'Did not process the planned full duration.')
    finally:
        capture.release()
        if encoder is not None:
            encoder.close()
    transfer_audio(silent_video, source, folder / 'annotated.mp4', folder / 'audio.log')
    elapsed = time.monotonic() - started
    summary = {'schema_version': 2, 'mode': 'streaming_sampled_enhanced', 'status': 'complete',
               'source_video': str(source), 'source_sha256': digest(source), 'source_fps': source_fps,
               'source_frame_count': source_count, 'processed_source_frames': plan['source_frames'],
               'source_duration_seconds': plan['source_duration_seconds'], 'frame_count': frame_count,
               'fps': plan['fps'], 'sample_stride': plan['stride'], 'detection_image_size': 640,
               'precision': 'FP16 CUDA' if cuda else 'FP32 CPU', 'states': dict(states),
               'assigned_frames': states['controlled'] + states['coasting'],
               'prediction_coverage': (states['controlled'] + states['coasting']) / frame_count,
               'raw_ball_detections': raw_count, 'filtered_ball_detections': filtered_count,
               'scene_start_frames': cut_frames, 'track_ids_created': next_identity - 1,
               'processing_seconds': elapsed, 'analysis_processing_fps': frame_count / elapsed,
               'peak_process_ram_gib_sampled': peak_ram / 2**30,
               'peak_cuda_reserved_mib': torch.cuda.max_memory_reserved(torch_device) / 2**20 if cuda else 0,
               'possession_config': asdict(config), 'team_prompts': [team_1, team_2], 'samples': samples,
               'audio': 'source audio included if present; re-encoded AAC',
               'limits': ['Automatic predictions, not ground truth; confidence scores are heuristic.',
                          'Sampled analysis changes temporal detail; not a fair baseline accuracy comparison.',
                          'Tracks reset at detected hard cuts; no identity across cuts or replay de-duplication.',
                          'Online mode displays observed balls only; no future-frame interpolation.',
                          'No validated pass/shot statistics, court calibration, or physical speed.']}
    write_json(folder / 'summary.json', summary)
    write_json(folder / 'progress.json', {'status': 'complete', 'frames_completed': frame_count,
                                        'frames_total': frame_count, 'percent': 100, 'elapsed_seconds': elapsed})
    print(f'COMPLETE: {frame_count} frames, {plan["source_duration_seconds"]:.2f}s source duration. {folder}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('--output-folder', required=True)
    parser.add_argument('--sample-fps', type=float, default=None)
    parser.add_argument('--full-rate', action='store_true', help='Robust mode: analyse every source frame')
    parser.add_argument('--possession-mode', choices=('current','revised'), default='current',
                        help='Robust mode: revised possession remains experimental after a failed quality gate')
    parser.add_argument('--tracking-mode', choices=('legacy', 'robust'), default='legacy')
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--cpu-threads', type=int, default=8)
    parser.add_argument('--full-precision', action='store_true')
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--max-source-frames', type=int, default=0)
    parser.add_argument('--device', default='0')
    parser.add_argument('--config')
    parser.add_argument('--team-1', default='white shirt')
    parser.add_argument('--team-2', default='blue shirt')
    args = parser.parse_args()
    try:
        if args.tracking_mode == 'robust':
            if args.sample_fps is not None and args.full_rate:
                parser.error('Choose --sample-fps or --full-rate, not both.')
            from robust_stream import run as run_robust
            from trackers.robust import TrackingConfig
            config = TrackingConfig(image_size=args.image_size, batch_size=args.batch_size,
                                    cpu_threads=args.cpu_threads, half=not args.full_precision)
            run_robust(args.source, args.output_folder, args.max_source_frames, args.device,
                       args.config, args.team_1, args.team_2, config, args.start_frame,
                       sample_fps=None if args.full_rate else (args.sample_fps if args.sample_fps is not None else 15),
                       possession_mode=args.possession_mode)
        else:
            if args.full_rate:
                parser.error('--full-rate is available in robust mode only.')
            if args.start_frame:
                parser.error('--start-frame is available in robust mode only.')
            run(args.source, args.output_folder, args.sample_fps if args.sample_fps is not None else 15, args.max_source_frames,
                args.device, args.config, args.team_1, args.team_2)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        parser.exit(2, f'Streaming analysis stopped: {error}\n')


if __name__ == '__main__':
    main()
