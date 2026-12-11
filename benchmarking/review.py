"""Loopback-only frame review; no video/model frames accumulate in memory."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

import cv2

from .data import (digest, load_manifest, load_trace, read_json, require,
                   validate_annotation, write_json)


def create_server(manifest_path, port=8765):
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    clips = {clip['id']: clip for clip in manifest['clips']}
    traces = {identity: load_trace(manifest_path.parent / clip['trace'], clip)
              for identity, clip in clips.items()}
    save_lock = Lock()
    page = Path(__file__).with_name('review.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send(self, content, content_type='application/json', status=200):
            if isinstance(content, (dict, list)):
                content = json.dumps(content, allow_nan=False).encode('utf-8')
            elif isinstance(content, str):
                content = content.encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(content)

        def check_origin(self):
            allowed = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            host = self.headers.get('Host')
            require(host in allowed, 'Only local review requests are accepted.')
            origin = self.headers.get('Origin')
            require(origin is None or origin == f'http://{host}', 'Cross-origin requests are rejected.')

        def target(self):
            query = parse_qs(urlparse(self.path).query)
            identity = query.get('id', [''])[0]
            require(identity in clips, 'Unknown clip ID.')
            return clips[identity], query

        def do_GET(self):
            try:
                self.check_origin()
                route = urlparse(self.path).path
                if route == '/':
                    return self.send(page, 'text/html; charset=utf-8')
                if route == '/api/manifest':
                    return self.send({'clips': [{key: clip[key] for key in
                                      ('id', 'game_id', 'split', 'fps', 'frame_count')} for clip in clips.values()]})
                clip, query = self.target()
                if route == '/api/clip':
                    path = manifest_path.parent / clip['annotation']
                    # A revision must describe exactly the labels sent to this window.
                    # Otherwise a concurrent save can pair stale labels with a new
                    # revision and bypass the next save's conflict check.
                    with save_lock:
                        annotation = read_json(path)
                        revision = digest(path)
                    validate_annotation(annotation, clip, traces[clip['id']])
                    return self.send({'clip': clip, 'annotation': annotation, 'revision': revision,
                                      'players_by_frame': [row['players'] for row in traces[clip['id']]]})
                if route == '/api/frame':
                    index = int(query.get('index', ['-1'])[0])
                    require(0 <= index < clip['frame_count'], 'Frame index is outside the clip.')
                    capture = cv2.VideoCapture(str(manifest_path.parent / clip['video']))
                    try:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                        ok, frame = capture.read()
                        require(ok, 'Could not decode source frame.')
                        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        require(ok, 'Could not encode review frame.')
                        return self.send(encoded.tobytes(), 'image/jpeg')
                    finally:
                        capture.release()
                self.send({'error': 'Unknown route.'}, status=404)
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.send({'error': str(error)}, status=400)

        def do_POST(self):
            try:
                self.check_origin()
                require(urlparse(self.path).path == '/api/annotation', 'Unknown save route.')
                require(self.headers.get('Content-Type', '').split(';')[0] == 'application/json',
                        'Save requests require JSON.')
                length = int(self.headers.get('Content-Length', '0'))
                require(0 < length <= 2 * 1024 * 1024, 'Annotation request size is invalid.')
                clip, _ = self.target()
                body = json.loads(self.rfile.read(length))
                require(isinstance(body, dict), 'Save request must be an object.')
                annotation = body['annotation']
                validate_annotation(annotation, clip, traces[clip['id']])
                path = manifest_path.parent / clip['annotation']
                with save_lock:
                    if body.get('revision') != digest(path):
                        return self.send({'error': 'Labels changed in another window. Reload before saving.'}, status=409)
                    write_json(path.with_suffix('.previous.json'), read_json(path))
                    write_json(path, annotation)
                    revision = digest(path)
                self.send({'saved': True, 'revision': revision, 'status': annotation['status']})
            except (ValueError, KeyError, TypeError, OSError) as error:
                self.send({'error': str(error)}, status=400)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)
