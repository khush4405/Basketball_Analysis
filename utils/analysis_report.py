"""Observation provenance, scene boundaries and unlabelled comparison reports."""
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path

import cv2
import numpy as np


def detect_scene_cuts(frames, pixel_threshold=0.25, histogram_threshold=0.55):
    """Conservative hard-cut heuristic; not a replay/dead-ball classifier."""
    cuts = [0] if frames else []
    previous = previous_histogram = None
    for index, frame in enumerate(frames):
        small = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY)
        histogram = cv2.calcHist([small], [0], None, [32], [0, 256])
        cv2.normalize(histogram, histogram)
        if previous is not None:
            difference = float(np.abs(small.astype(float) - previous).mean()) / 255
            distance = cv2.compareHist(previous_histogram, histogram, cv2.HISTCMP_BHATTACHARYYA)
            if difference > pixel_threshold and distance > histogram_threshold:
                cuts.append(index)
        previous, previous_histogram = small, histogram
    return cuts


def write_analysis_report(output_video, source, fps, player_tracks, assignments, raw_balls,
                          filtered_balls, display_balls, predictions, selected_method,
                          scene_cuts, config, settings, baseline_balls=None):
    """Write strict JSON: no fabricated labels, accuracy claims or NaN values."""
    path = Path(output_video)
    path.parent.mkdir(parents=True, exist_ok=True)
    cuts = set(scene_cuts)
    frame_count = len(player_tracks)
    if (not math.isfinite(fps) or fps <= 0 or any(len(frames) != frame_count for frames in
            [assignments, raw_balls, filtered_balls, display_balls, *predictions.values()])
            or (baseline_balls is not None and len(baseline_balls) != frame_count)):
        raise ValueError('Reports require positive FPS and aligned frame data')
    trace_path = path.with_suffix('.analysis.jsonl')
    with trace_path.open('w', encoding='utf-8') as stream:
        for index in range(frame_count):
            row = {
                'frame_index': index,
                'timestamp_seconds': index / fps,
                'scene_start': index in cuts,
                'players': [{'track_id': int(track_id), 'bbox': info['bbox'],
                             'team_id': int(assignments[index].get(track_id, -1))}
                            for track_id, info in player_tracks[index].items()],
                'ball_raw': raw_balls[index].get(1),
                'ball_filtered': filtered_balls[index].get(1),
                'ball_display': display_balls[index].get(1),
                'ball_baseline_processed': baseline_balls[index].get(1) if baseline_balls is not None else None,
                'methods': {name: rows[index] for name, rows in predictions.items()},
            }
            stream.write(json.dumps(row, allow_nan=False) + '\n')

    methods = {}
    for name, rows in predictions.items():
        states = Counter(row['state'] for row in rows)
        assigned = sum(row['owner'] != -1 for row in rows)
        # Count direct switches only. This is an unlabelled diagnostic, not a false-switch metric.
        switches = sum(index not in cuts and rows[index - 1]['owner'] != -1
                       and row['owner'] != -1 and rows[index - 1]['owner'] != row['owner']
                       for index, row in enumerate(rows) if index > 0)
        methods[name] = {'assigned_frames': assigned, 'unknown_or_unassigned_frames': frame_count - assigned,
                         'prediction_coverage': assigned / frame_count if frame_count else 0,
                         'direct_owner_switches': switches, 'states': dict(states)}
    summary = {
        'schema_version': 1, 'source_video': str(Path(source).resolve()), 'fps': fps,
        'frame_count': frame_count, 'duration_seconds': frame_count / fps,
        'selected_method': selected_method, 'scene_start_frames': sorted(cuts),
        'possession_config': asdict(config), 'processing_settings': settings,
        'raw_ball_detections': sum(bool(frame) for frame in raw_balls),
        'filtered_ball_detections': sum(bool(frame) for frame in filtered_balls),
        'interpolated_display_frames': sum(frame.get(1, {}).get('source') == 'interpolated'
                                           for frame in display_balls),
        'methods': methods,
        'evaluation_status': 'unlabelled; coverage and switch counts are not accuracy',
        'confidence_semantics': 'detector confidence retained; possession scores are uncalibrated heuristics',
        'event_status': 'tutorial pass/interception rules retained; event validation is a later step',
    }
    summary_path = path.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return trace_path, summary_path


def draw_analysis_status(frames, rows, ball_tracks, method):
    """Draw concise evidence status on the existing tutorial video."""
    for frame, row, ball_frame in zip(frames, rows, ball_tracks):
        ball = ball_frame.get(1)
        if ball is None:
            evidence = 'ball missing'
        elif ball.get('observed'):
            evidence = f"ball observed {ball['confidence']:.2f}"
        else:
            evidence = 'ball interpolated'
        owner = row['owner'] if row['owner'] != -1 else 'unknown'
        text = f"{method} | owner {owner} | {row['state']} | {evidence}"
        width = min(frame.shape[1] - 8, 925)
        x, y = 8, frame.shape[0] - 12
        cv2.rectangle(frame, (x - 4, y - 24), (width, y + 5), (25, 25, 25), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frames
