from ultralytics import YOLO
import supervision as sv
import numpy as np
import pandas as pd
import sys 
sys.path.append('../')
from utils import read_stub, save_stub


class BallTracker:
    """
    A class that handles basketball detection and tracking using YOLO.

    This class provides methods to detect the ball in video frames, process detections
    in batches, and refine tracking results through filtering and interpolation.
    """
    CACHE_SCHEMA = 2

    def __init__(self, model_path, batch_size=1, device='0'):
        self.model = YOLO(model_path) 
        self.batch_size = batch_size
        self.device = device

    def detect_frames(self, frames):
        """
        Detect the ball in a sequence of frames using batch processing.

        Args:
            frames (list): List of video frames to process.

        Returns:
            list: YOLO detection results for each frame.
        """
        batch_size=self.batch_size
        detections = [] 
        for i in range(0,len(frames),batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size],conf=0.5, device=self.device)
            detections += [detection.cpu() for detection in detections_batch]
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Get ball tracking results for a sequence of frames with optional caching.

        Args:
            frames (list): List of video frames to process.
            read_from_stub (bool): Whether to attempt reading cached results.
            stub_path (str): Path to the cache file.

        Returns:
            list: List of dictionaries containing ball tracking information for each frame.
        """
        cached = read_stub(read_from_stub,stub_path)
        if isinstance(cached, dict) and cached.get('schema_version') == self.CACHE_SCHEMA:
            tracks = cached.get('tracks', [])
            if len(tracks) == len(frames):
                return tracks
        elif cached is not None:
            print('Refreshing ball cache to retain detector confidence.', flush=True)

        detections = self.detect_frames(frames)

        tracks=[]

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}

            # Covert to supervision Detection format
            detection_supervision = sv.Detections.from_ultralytics(detection)

            tracks.append({})
            chosen_bbox =None
            max_confidence = 0
            
            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                confidence = frame_detection[2]
                
                if cls_id == cls_names_inv['Ball']:
                    if max_confidence<confidence:
                        chosen_bbox = bbox
                        max_confidence = confidence

            if chosen_bbox is not None:
                tracks[frame_num][1] = {
                    "bbox": chosen_bbox,
                    "confidence": float(max_confidence),
                    "observed": True,
                    "source": "detector",
                }

        if stub_path is not None:
            save_stub(stub_path, {'schema_version': self.CACHE_SCHEMA, 'tracks': tracks})
        
        return tracks

    def remove_wrong_detections(self,ball_positions, scene_cuts=()):
        """
        Filter out incorrect ball detections based on maximum allowed movement distance.

        Args:
            ball_positions (list): List of detected ball positions across frames.

        Returns:
            list: Filtered ball positions with incorrect detections removed.
        """
        
        maximum_allowed_distance = 25
        last_good_frame_index = -1
        scene_cuts = set(scene_cuts)

        for i in range(len(ball_positions)):
            if i in scene_cuts:
                last_good_frame_index = -1
            current_box = ball_positions[i].get(1, {}).get('bbox', [])

            if len(current_box) == 0:
                continue

            if last_good_frame_index == -1:
                # First valid detection
                last_good_frame_index = i
                continue

            last_good_box = ball_positions[last_good_frame_index].get(1, {}).get('bbox', [])
            frame_gap = i - last_good_frame_index
            adjusted_max_distance = maximum_allowed_distance * frame_gap

            if np.linalg.norm(np.array(last_good_box[:2]) - np.array(current_box[:2])) > adjusted_max_distance:
                ball_positions[i] = {}
            else:
                last_good_frame_index = i

        return ball_positions

    def interpolate_ball_positions(self,ball_positions, max_gap_frames=None, scene_cuts=()):
        """
        Fill gaps while retaining the distinction between observations and estimates.

        With no gap limit, retain the tutorial's interpolation/backfill behaviour.
        With a limit, fill only short gaps bracketed by detections within one scene.
        Inferred coordinates have confidence=None, never detector confidence.

        Args:
            ball_positions (list): List of ball positions with potential gaps.

        Returns:
            list: List of ball positions with interpolated values filling the gaps.
        """
        if max_gap_frames is not None and max_gap_frames < 0:
            raise ValueError('max_gap_frames must be non-negative')
        boxes = [frame.get(1, {}).get('bbox', [np.nan] * 4) for frame in ball_positions]
        valid = [len(box) == 4 and bool(np.isfinite(box).all())
                 and box[2] > box[0] and box[3] > box[1] for box in boxes]
        boxes = [box if ok else [np.nan] * 4 for box, ok in zip(boxes, valid)]
        if max_gap_frames is None:
            values = pd.DataFrame(boxes, columns=['x1', 'y1', 'x2', 'y2']).interpolate().bfill().to_numpy()
        else:
            values = np.asarray(boxes, dtype=float).reshape(-1, 4)
            indices = [i for i, ok in enumerate(valid) if ok]
            cuts = set(scene_cuts)
            for left, right in zip(indices, indices[1:]):
                if right - left - 1 > max_gap_frames or any(left < cut <= right for cut in cuts):
                    continue
                for i in range(left + 1, right):
                    ratio = (i - left) / (right - left)
                    values[i] = (1 - ratio) * values[left] + ratio * values[right]

        output = []
        for i, box in enumerate(values):
            if not np.isfinite(box).all():
                output.append({})
            elif valid[i]:
                output.append({1: dict(ball_positions[i][1], bbox=box.tolist())})
            else:
                output.append({1: {'bbox': box.tolist(), 'confidence': None,
                                   'observed': False, 'source': 'interpolated'}})
        return output
