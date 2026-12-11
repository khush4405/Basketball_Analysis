"""Benchmark files, identity mappings and strict annotation validation."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import cv2


METHODS = ('baseline', 'temporal', 'enhanced')
STATES = ('controlled', 'unknown', 'no_owner', 'airborne')
VISIBILITY = ('visible', 'occluded', 'uncertain')


def read_json(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    require(isinstance(value, dict), 'JSON documents must contain an object.')
    return value


def write_json(path, value):
    """Replace a complete file atomically; never leave a half-written annotation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def interval(row, count):
    require(isinstance(row, dict), 'Interval records must be objects.')
    start, end = row.get('start_frame'), row.get('end_frame')
    require(integer(start) and integer(end) and 0 <= start < end <= count,
            'Intervals require integer frames: 0 <= start < end <= frame count (end excluded).')
    return start, end


def load_manifest(path, verify=True):
    path = Path(path).resolve()
    manifest = read_json(path)
    require(manifest.get('schema_version') == 1, 'Unsupported manifest version.')
    clips = manifest.get('clips', [])
    require(isinstance(clips, list) and clips, 'Manifest must contain clips.')
    identifiers, games, sources = set(), {}, {}
    for clip in clips:
        require(isinstance(clip, dict), 'Clip records must be objects.')
        require(isinstance(clip.get('id'), str) and clip['id'] and clip['id'] not in identifiers,
                'Clip IDs must be nonempty and unique.')
        identifiers.add(clip['id'])
        require(clip.get('split') in ('development', 'test'), 'Invalid split.')
        game = clip.get('game_id')
        require(isinstance(game, str) and game, 'Every clip needs a game ID.')
        require(game not in games or games[game] == clip['split'],
                'Game leakage: all clips from a game must use the same split.')
        games[game] = clip['split']
        source_hash = clip.get('video_sha256')
        require(isinstance(source_hash, str) and len(source_hash) == 64, 'Missing source video fingerprint.')
        require(source_hash not in sources or sources[source_hash] == clip['split'],
                'Source video leakage: identical source files cannot appear in both splits.')
        sources[source_hash] = clip['split']
        require(integer(clip.get('frame_count')) and clip['frame_count'] > 0,
                'Frame count must be a positive integer.')
        fps = clip.get('fps')
        require(isinstance(fps, (int, float)) and not isinstance(fps, bool)
                and math.isfinite(fps) and fps > 0, 'FPS must be finite and positive.')
        for key in ('video', 'trace', 'annotation'):
            require(isinstance(clip.get(key), str) and clip[key], f'Missing {key} path.')
        if verify:
            for key in ('video', 'trace', *(('summary',) if 'summary' in clip else ())):
                require(digest(path.parent / clip[key]) == clip[f'{key}_sha256'],
                        f"{clip['id']}: {key} changed after preparation; review provenance before rebuilding.")
    return manifest


def load_trace(path, clip):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    require(len(rows) == clip['frame_count'], 'Trace length differs from the frozen clip.')
    for index, row in enumerate(rows):
        require(isinstance(row, dict), 'Trace records must be objects.')
        timestamp = row.get('timestamp_seconds')
        require(integer(row.get('frame_index')) and row['frame_index'] == index and
                isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool)
                and math.isfinite(timestamp) and math.isclose(timestamp, index / clip['fps'], abs_tol=1e-6),
                'Trace frame indices/timestamps must align with source FPS.')
        require(isinstance(row.get('methods'), dict) and all(name in row['methods'] for name in METHODS),
                'Trace is missing a method.')
        require(type(row.get('scene_start')) is bool, 'Trace must explicitly mark scene boundaries.')
        require(isinstance(row.get('players'), list) and all(isinstance(p, dict) for p in row['players']),
                'Trace players must be a list of objects.')
        ids = [p['track_id'] for p in row['players']]
        require(all(integer(identity) and identity >= 0 for identity in ids), 'Invalid player tracking ID.')
        require(len(ids) == len(set(ids)), 'Duplicate tracking ID in a frame.')
        for name in METHODS:
            prediction = row['methods'][name]
            require(isinstance(prediction, dict), 'Prediction records must be objects.')
            owner, state, confidence = prediction['owner'], prediction['state'], prediction.get('confidence')
            require(integer(owner) and (owner == -1 or owner in ids), 'Owner is absent from player tracks.')
            require(state in ('controlled', 'coasting', 'unknown', 'unassigned') and
                    ((owner != -1) == (state in ('controlled', 'coasting'))), 'Owner and state conflict.')
            require(confidence is None or (isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool) and math.isfinite(confidence)
                    and 0 <= confidence <= 1), 'Invalid heuristic confidence.')
    return rows


def empty_annotation(clip):
    return {'schema_version': 1, 'clip_id': clip['id'], 'video_sha256': clip['video_sha256'],
            'trace_sha256': clip['trace_sha256'], 'status': 'draft', 'annotator': '',
            'players': [], 'track_mapping': [], 'possession': [], 'passes': [],
            'events_reviewed': False}


def validate_annotation(annotation, clip, rows):
    require(isinstance(annotation, dict), 'Annotation must be an object.')
    require(annotation.get('schema_version') == 1 and annotation.get('clip_id') == clip['id'],
            'Annotation belongs to a different clip or schema.')
    for key in ('video_sha256', 'trace_sha256'):
        require(annotation.get(key) == clip[key], 'Annotation fingerprint differs from frozen inputs.')
    require(annotation.get('status') in ('draft', 'reviewed'), 'Invalid annotation status.')
    require(isinstance(annotation.get('annotator'), str), 'Annotator must be text.')
    require(type(annotation.get('events_reviewed')) is bool, 'Events reviewed must be true or false.')
    for key in ('players', 'track_mapping', 'possession', 'passes'):
        require(isinstance(annotation.get(key), list), f'{key} must be a list.')
    players = {}
    for player in annotation['players']:
        require(isinstance(player, dict), 'Player records must be objects.')
        identity, team = player.get('id'), player.get('team')
        require(isinstance(identity, str) and identity.strip() and not identity.startswith('__')
                and identity not in players, 'Player IDs must be unique nonempty text, without __ prefix.')
        require(isinstance(team, str) and team.strip(), 'Each player needs a stable team ID.')
        players[identity] = team
    mapping = {}
    count = clip['frame_count']
    occupied_players = set()
    for row in annotation['track_mapping']:
        start, end = interval(row, count)
        track, player = row.get('track_id'), row.get('player_id')
        require(integer(track) and track >= 0 and player in players, 'Invalid track/player mapping.')
        require(any(any(p['track_id'] == track for p in rows[i]['players']) for i in range(start, end)),
                'Mapped track never appears in that interval.')
        for index in range(start, end):
            require((index, track) not in mapping and (index, player) not in occupied_players,
                    'Overlapping identity mappings: one track and one player per frame.')
            mapping[index, track] = player
            occupied_players.add((index, player))
    labels = {}
    for row in annotation['possession']:
        start, end = interval(row, count)
        state, owner = row.get('state'), row.get('owner')
        require(state in STATES and row.get('visibility') in VISIBILITY, 'Invalid state or visibility.')
        require(owner in players if state == 'controlled' else owner is None,
                'Controlled intervals need a known owner; other states need null owner.')
        for index in range(start, end):
            require(index not in labels, 'Possession intervals overlap.')
            labels[index] = row
    events = set()
    for event in annotation['passes']:
        require(isinstance(event, dict), 'Pass records must be objects.')
        frame, sender, receiver = event.get('frame_index'), event.get('sender'), event.get('receiver')
        require(integer(frame) and 0 <= frame < count, 'Pass timestamp is outside the clip.')
        require(sender in players and receiver in players and sender != receiver
                and players[sender] == players[receiver], 'Pass endpoints must be distinct teammates.')
        require((frame, sender, receiver) not in events, 'Duplicate annotated pass.')
        events.add((frame, sender, receiver))
    if annotation['status'] == 'reviewed':
        require(annotation['annotator'].strip(), 'Reviewed annotations need an annotator/provenance name.')
        require(len(labels) == count, 'Reviewed clips must label every frame; use unknown for ambiguity.')
    return mapping, labels


def prepare(folder, traces, game_ids, split='development', test_games=()):
    folder = Path(folder).resolve()
    require(not folder.exists(), 'Benchmark folder already exists; choose a new folder to preserve labels.')
    require(len(traces) == len(game_ids) and traces, 'Supply one game ID per trace.')
    require(split in ('development', 'test'), 'Invalid split.')
    require(not test_games or split == 'development', '--test-game requires the default development split.')
    require(set(test_games) <= set(game_ids), 'Every test game must match a supplied game ID.')
    # Validate everything before creating the new folder.
    prepared = []
    for index, (trace, game_id) in enumerate(zip(traces, game_ids), 1):
        trace = Path(trace).resolve()
        require(trace.name.endswith('.analysis.jsonl'), 'Expected an .analysis.jsonl trace file.')
        require(isinstance(game_id, str) and game_id.strip(), 'Game ID cannot be empty.')
        summary_path = trace.with_name(trace.name.replace('.analysis.jsonl', '.summary.json'))
        summary = read_json(summary_path)
        require(integer(summary['frame_count']) and summary['frame_count'] > 0,
                'Summary frame count must be a positive integer.')
        require(isinstance(summary['fps'], (int, float)) and not isinstance(summary['fps'], bool)
                and math.isfinite(summary['fps']) and summary['fps'] > 0, 'Summary FPS must be positive.')
        video = Path(summary['source_video']).resolve()
        capture = cv2.VideoCapture(str(video))
        try:
            require(capture.isOpened(), f'Cannot open video: {video}')
            require(summary['frame_count'] <= capture.get(cv2.CAP_PROP_FRAME_COUNT),
                    'Trace exceeds source video length.')
            require(math.isclose(summary['fps'], capture.get(cv2.CAP_PROP_FPS), rel_tol=1e-5),
                    'Video and trace frame rates differ.')
        finally:
            capture.release()
        clip_id = f'clip_{index:02d}'
        clip = {'id': clip_id, 'game_id': game_id, 'split': 'test' if game_id in test_games else split,
                'video': os.path.relpath(video, folder), 'video_sha256': digest(video),
                'trace': f'traces/{clip_id}.analysis.jsonl', 'trace_sha256': digest(trace),
                'summary': f'traces/{clip_id}.summary.json', 'summary_sha256': digest(summary_path),
                'annotation': f'annotations/{clip_id}.json',
                'fps': summary['fps'], 'frame_count': summary['frame_count']}
        load_trace(trace, clip)
        prepared.append((trace, summary_path, clip))
    manifest = {'schema_version': 1, 'purpose': 'Pilot labels; no accuracy claims until independent review.',
                'timing': 'Constant frame rate; frame index / FPS; intervals exclude end_frame.',
                'clips': [clip for _, _, clip in prepared]}
    source_splits = {}
    for _, _, clip in prepared:
        source_hash = clip['video_sha256']
        require(source_hash not in source_splits or source_splits[source_hash] == clip['split'],
                'Source video leakage: identical source files cannot appear in both splits.')
        source_splits[source_hash] = clip['split']
    (folder / 'traces').mkdir(parents=True)
    for trace, summary_path, clip in prepared:
        shutil.copyfile(trace, folder / clip['trace'])
        shutil.copyfile(summary_path, folder / clip['summary'])
        write_json(folder / clip['annotation'], empty_annotation(clip))
    write_json(folder / 'manifest.json', manifest)
    return folder / 'manifest.json'
