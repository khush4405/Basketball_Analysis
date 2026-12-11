"""Independently decode and check a completed sampled-streaming result."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg

from benchmarking.data import digest, read_json, require, write_json


def verify(folder):
    folder = Path(folder).resolve()
    summary = read_json(folder / 'summary.json')
    require(summary['status'] == 'complete', 'Processing did not complete.')
    source = Path(summary['source_video'])
    require(digest(source) == summary['source_sha256'], 'Source changed after analysis.')
    source_cap = cv2.VideoCapture(str(source))
    width = int(source_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(source_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    require(int(source_cap.get(cv2.CAP_PROP_FRAME_COUNT)) == summary['source_frame_count'], 'Wrong source count.')
    source_cap.release()
    count = 0
    cut_frames, states = [], {}
    samples = {row['frame_index']: row for row in summary['samples']}
    image_labels = []
    with (folder / 'analysis.jsonl').open(encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            require(row['frame_index'] == index and row['source_frame_index'] == summary.get('source_start_frame',0) + index * summary['sample_stride'],
                    'Nonconsecutive sample/source frame indices.')
            require(math.isclose(row['timestamp_seconds'], row['source_frame_index'] / summary['source_fps'], abs_tol=1e-7),
                    'Wrong source timestamp.')
            identities = {player['track_id'] for player in row['players']}
            require(len(identities) == len(row['players']), 'Duplicate track ID in a frame.')
            for player in row['players']:
                bbox = player['bbox']
                require(len(bbox) == 4 and all(math.isfinite(v) for v in bbox)
                        and 0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height,
                        'Invalid player box.')
                require(player['team_id'] in (-1, 1, 2), 'Invalid team label.')
            prediction = row['methods']['enhanced']
            require(prediction['owner'] == -1 or prediction['owner'] in identities, 'Owner absent from tracks.')
            require(prediction['state'] in ('controlled', 'coasting', 'unknown', 'unassigned'), 'Unknown possession state.')
            require((prediction['owner'] != -1) == (prediction['state'] in ('controlled', 'coasting')), 'State/owner mismatch.')
            if prediction['state'] == 'controlled':
                ball = row['ball_filtered']
                require(ball and ball['observed'] is True and
                        ball['confidence'] >= summary['possession_config']['min_ball_confidence'],
                        'Confirmed owner without real ball evidence.')
            if summary['schema_version'] >= 3:
                observed_ids = {p['track_id'] for p in row['players'] if p['observed']}
                require(prediction['owner'] == -1 or prediction['owner'] in observed_ids,
                        'Possession assigned to predicted-only player.')
                display = row['ball_display']
                require(row['ball_state'] in ('observed','predicted','lost'), 'Invalid ball state')
                if display:
                    require(row['ball_state'] == display['state'], 'Ball display state mismatch')
                    if not display['observed']:
                        require(display['confidence'] is None and row['ball_filtered'] is None,
                                'Prediction presented as detector evidence')
                        require(display['age_seconds'] <= summary['tracking_config']['ball_prediction_seconds']+1e-8,
                                'Ball prediction exceeded timeout')
                else:
                    require(row['ball_state'] == 'lost', 'Missing display not marked lost')
            if summary['schema_version'] >= 4:
                require(row['methods']['enhanced'] == row['methods'][summary['possession_mode']], 'Selected method mismatch')
                for method in ('current','revised'):
                    item=row['methods'][method]
                    require(item['team_id'] in (-1,1,2),'Invalid possession team')
                    require(item['owner']==-1 or item['owner'] in observed_ids,'Unobserved owner')
                if not row['scene_usable_for_possession']:
                    require(row['methods']['revised']['owner']==-1,'Ownership in excluded scene')
            if row['scene_start']:
                cut_frames.append(index)
                require(prediction['owner'] == -1, 'Ownership bridged a detected scene cut.')
            states[prediction['state']] = states.get(prediction['state'], 0) + 1
            if index in samples:
                image = cv2.imread(str(folder / samples[index]['image']))
                require(image is not None, 'Representative image is missing/unreadable.')
                image_labels.append(dict(row, image=samples[index]['image'], label_source='model_prediction'))
            count += 1
    require(count == summary['frame_count'], 'Trace count differs from summary.')
    if summary['schema_version'] >= 4:
        import csv
        with (folder/'possession_timeline.csv').open(encoding='utf-8',newline='') as handle:
            intervals=list(csv.DictReader(handle))
        expected_start=summary.get('source_start_frame',0)/summary['source_fps']
        for interval in intervals:
            start,end,duration=(float(interval[k]) for k in ('start_seconds','end_seconds','duration_seconds'))
            require(math.isclose(start,expected_start,abs_tol=1e-7) and end>start,'Timeline gap or overlap')
            require(math.isclose(duration,end-start,abs_tol=1e-7),'Incorrect interval duration')
            expected_start=end
        duration=expected_start-summary.get('source_start_frame',0)/summary['source_fps']
        require(math.isclose(duration,summary['source_duration_seconds'],abs_tol=1e-7),'Timeline duration differs from source')
        teams=read_json(folder/'team_summary.json')
        require(math.isclose(sum(teams['state_seconds'].values()),duration,abs_tol=1e-7),'Team duration accounting mismatch')
    require(cut_frames == summary['scene_start_frames'] and states == summary['states'], 'Summary counters differ from trace.')
    cap = cv2.VideoCapture(str(folder / 'annotated.mp4'))
    require(cap.isOpened(), 'Output video is unreadable.')
    fps = cap.get(cv2.CAP_PROP_FPS)
    require(math.isclose(fps, summary['fps'], rel_tol=1e-6), 'Output FPS differs from planned timebase.')
    decoded = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            expected = summary.get('output_dimensions',[width,height+168])
            require(frame.shape[:2] == (expected[1],expected[0]), 'Output dimensions changed.')
            decoded += 1
            if decoded % 1000 == 0:
                print(f'Validated {decoded}/{count} output frames', flush=True)
    finally:
        cap.release()
    require(decoded == count, 'Output did not retain every planned analysis frame.')
    require(abs(decoded / fps - summary['source_duration_seconds']) <= 1 / fps + 1e-6,
            'Output running time differs from source selection.')
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run([executable, '-hide_banner', '-i', str(folder / 'annotated.mp4')],
                           capture_output=True, text=True, timeout=30)
    require('Video: h264' in probe.stderr, 'Output is not H.264.')
    audio_present = 'Audio: aac' in probe.stderr
    if audio_present:
        audio_check = subprocess.run([executable, '-hide_banner', '-v', 'error', '-i', str(folder / 'annotated.mp4'),
                                      '-vn', '-f', 'null', '-'], capture_output=True, text=True, timeout=120)
        require(audio_check.returncode == 0 and not audio_check.stderr.strip(), 'Audio decode failed.')
    write_json(folder / 'frame_labels.json', {'label_source': 'automatic predictions; not ground truth',
               'source_video': str(source), 'source_sha256': summary['source_sha256'], 'samples': image_labels})
    result = {'status': 'PASS', 'trace_frames': count, 'decoded_video_frames': decoded,
              'output_fps': fps, 'output_duration_seconds': decoded / fps,
              'source_duration_seconds': summary['source_duration_seconds'],
              'source_frames_covered': summary['processed_source_frames'], 'audio_aac_present': audio_present,
              'representative_images_checked': len(image_labels), 'source_sha256_unchanged': True,
              'scene_boundaries_checked': len(cut_frames), 'prediction_provenance': 'automatic; accuracy not measured'}
    write_json(folder / 'validation.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    args = parser.parse_args()
    verify(args.folder)
