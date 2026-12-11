"""Render readable videos and sampled frame images from frozen model predictions.

This is a display/export step only. It does not train, relabel, or change inference.
Labels are explicitly model predictions, never independently reviewed ground truth.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from benchmarking.data import digest, load_trace, read_json, require, write_json


COLORS = {1: (245, 245, 245), 2: (255, 210, 55)}


def text_line(frame, text, origin, color=(240, 240, 240), scale=.6):
    width = frame.shape[1] - origin[0] - 10
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width and scale > .2:
        scale -= .025
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def box_label(frame, bbox, label, color, thickness=2):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
    y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    scale = max(.4, min(.65, width / 1000))
    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    label_x = max(0, min(x1, width - text_width - 8))
    label_y = max(text_height + 7, y1)
    cv2.rectangle(frame, (label_x, label_y - text_height - 7),
                  (label_x + text_width + 7, label_y + 1), (20, 25, 30), -1)
    cv2.putText(frame, label, (label_x + 3, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def render_frame(original, row, method, fps, team_names, selected_method):
    frame = original.copy()
    prediction = row['methods'][method]
    owner = prediction['owner']
    for player in row['players']:
        track, team = player['track_id'], player['team_id']
        label = f'ID {track} | T{team}'
        color = COLORS.get(team, (160, 160, 160))
        if track == owner:
            label += ' | OWNER'
            color = (75, 245, 130)
        box_label(frame, player['bbox'], label, color, 3 if track == owner else 2)
    ball = (row.get('ball_display') if method == selected_method else row.get('ball_filtered'))
    if method in ('baseline', 'temporal'):
        ball = row.get('ball_baseline_processed')
    if ball:
        observed = ball.get('observed') is True
        label = 'BALL observed' if observed else 'BALL interpolated'
        box_label(frame, ball['bbox'], label, (80, 245, 150) if observed else (40, 165, 255))
    # Add a panel below the image rather than obscuring the cropped court/scoreboard.
    panel_height = 168
    canvas = cv2.copyMakeBorder(frame, 0, panel_height, 0, frame.shape[1] % 2,
                                cv2.BORDER_CONSTANT, value=(20, 25, 32))
    if canvas.shape[0] % 2:
        canvas = cv2.copyMakeBorder(canvas, 0, 1, 0, 0, cv2.BORDER_CONSTANT, value=(20, 25, 32))
    confidence = prediction.get('confidence')
    owner_text = f'ID {owner}' if owner != -1 else 'unknown / no owner assigned'
    evidence = row.get('ball_filtered')
    evidence_text = ('observed %.2f' % evidence['confidence'] if evidence and evidence.get('observed')
                     and evidence.get('confidence') is not None else 'missing / filtered out')
    lines = [f'{method.upper()} | frame {row["frame_index"]} | {row["frame_index"] / fps:.3f} s',
             f'Possession: {owner_text} | {prediction["state"]}',
             f'Observed ball evidence: {evidence_text}' + (f' | owner score {confidence:.2f}' if confidence is not None else ''),
             f'T1: {team_names[0]} | T2: {team_names[1]}',
             'Model predictions; owner scores are uncalibrated.',
             'IDs are tracks, not recognized people. No validated pass/shot score.']
    for index, line in enumerate(lines):
        text_line(canvas, line, (10, frame.shape[0] + 23 + index * 26), scale=.55)
    return canvas


def export(analysis, output_folder, method='enhanced', sample_seconds=1,
           team_names=('white jerseys', 'dark jerseys')):
    analysis = Path(analysis).resolve()
    require(analysis.name.endswith('.analysis.jsonl'), 'Expected an .analysis.jsonl file.')
    require(isinstance(sample_seconds, (int, float)) and math.isfinite(sample_seconds)
            and sample_seconds > 0, 'Sample interval must be finite and positive.')
    summary_path = analysis.with_name(analysis.name.replace('.analysis.jsonl', '.summary.json'))
    summary = read_json(summary_path)
    fps, count = summary['fps'], summary['frame_count']
    rows = load_trace(analysis, summary)
    require(method in rows[0]['methods'], 'Unknown possession method.')
    output = Path(output_folder).resolve()
    require(not output.exists(), 'Export folder already exists; choose a new folder to preserve results.')
    source = Path(summary['source_video']).resolve()
    capture = cv2.VideoCapture(str(source))
    writer = None
    saved = []
    try:
        require(capture.isOpened(), f'Cannot open source: {source}')
        require(math.isclose(capture.get(cv2.CAP_PROP_FPS), fps, rel_tol=1e-5), 'Source/trace FPS differ.')
        require(capture.get(cv2.CAP_PROP_FRAME_COUNT) >= count, 'Source is shorter than the trace.')
        output.mkdir(parents=True)
        (output / 'frames').mkdir()
        sample_frames = set(range(0, count, max(1, round(sample_seconds * fps)))) | {count - 1}
        for state in ('controlled', 'coasting', 'unknown', 'unassigned'):
            first = next((i for i, row in enumerate(rows) if row['methods'][method]['state'] == state), None)
            if first is not None:
                sample_frames.add(first)
        for index, row in enumerate(rows):
            ok, original = capture.read()
            require(ok, f'Source frame {index} is unreadable.')
            rendered = render_frame(original, row, method, fps, team_names, summary['selected_method'])
            if writer is None:
                writer = cv2.VideoWriter(str(output / 'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                         fps, (rendered.shape[1], rendered.shape[0]))
                require(writer.isOpened(), 'Could not create annotated video.')
            writer.write(rendered)
            if index in sample_frames:
                image_path = output / 'frames' / f'frame_{index:05d}.jpg'
                require(cv2.imwrite(str(image_path), rendered), f'Could not save {image_path}')
                saved.append({'image': str(image_path.relative_to(output)), 'frame_index': index,
                              'timestamp_seconds': row['timestamp_seconds'], 'players': row['players'],
                              'ball_raw': row.get('ball_raw'), 'ball_filtered': row.get('ball_filtered'),
                              'prediction': row['methods'][method], 'label_source': 'model_prediction'})
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    write_json(output / 'predicted_frame_labels.json', {'label_source': 'model_prediction; not reviewed ground truth',
               'source_video': str(source), 'source_sha256': digest(source), 'trace': str(analysis),
               'trace_sha256': digest(analysis), 'method': method, 'fps': fps, 'frame_count': count,
               'audio': 'not preserved by OpenCV rendering', 'samples': saved})
    return output / 'annotated.mp4'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--output-folder', required=True)
    parser.add_argument('--method', choices=('baseline', 'temporal', 'enhanced'), default='enhanced')
    parser.add_argument('--sample-seconds', type=float, default=1)
    parser.add_argument('--team-1', default='white jerseys')
    parser.add_argument('--team-2', default='dark jerseys')
    args = parser.parse_args()
    try:
        print(export(args.analysis, args.output_folder, args.method, args.sample_seconds, (args.team_1, args.team_2)))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f'Export error: {error}\n')


if __name__ == '__main__':
    main()
