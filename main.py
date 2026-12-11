import os
import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path
import cv2
import torch
from utils import read_video, save_video
from trackers import PlayerTracker, BallTracker
from team_assigner import TeamAssigner
from court_keypoint_detector import CourtKeypointDetector
from ball_aquisition import BallAquisitionDetector
from ball_aquisition.temporal_possession import (
    PossessionConfig, TemporalPossessionDetector, prediction, temporal_ablation
)
from utils.analysis_report import detect_scene_cuts, draw_analysis_status, write_analysis_report
from pass_and_interception_detector import PassAndInterceptionDetector
from tactical_view_converter import TacticalViewConverter
from speed_and_distance_calculator import SpeedAndDistanceCalculator
from drawers import (
    PlayerTracksDrawer, 
    BallTracksDrawer,
    CourtKeypointDrawer,
    TeamBallControlDrawer,
    FrameNumberDrawer,
    PassInterceptionDrawer,
    TacticalViewDrawer,
    SpeedAndDistanceDrawer
)
from configs import(
    STUBS_DEFAULT_PATH,
    PLAYER_DETECTOR_PATH,
    BALL_DETECTOR_PATH,
    COURT_KEYPOINT_DETECTOR_PATH,
    OUTPUT_VIDEO_PATH
)

def parse_args():
    parser = argparse.ArgumentParser(description='Basketball Video Analysis')
    parser.add_argument('input_video', type=str, help='Path to input video file')
    parser.add_argument('--output_video', type=str, default=OUTPUT_VIDEO_PATH, 
                        help='Path to output video file')
    parser.add_argument('--stub_path', type=str, default=STUBS_DEFAULT_PATH,
                        help='Path to stub directory')
    parser.add_argument('--max_frames', type=int, default=120,
                        help='Process the first N frames (default: 120); 0 loads the whole video into RAM')
    parser.add_argument('--batch_size', type=int, default=1, help='Detector batch size (default: 1 for 8 GB VRAM)')
    parser.add_argument('--device', default='0', help='YOLO device: 0 for GPU, cpu for CPU')
    parser.add_argument('--team_1', default='white shirt', help='Team 1 jersey description for FashionCLIP')
    parser.add_argument('--team_2', default='dark blue shirt', help='Team 2 jersey description for FashionCLIP')
    parser.add_argument('--fresh', action='store_true', help='Recompute this clip instead of reading cached results')
    parser.add_argument('--method', choices=['baseline', 'temporal', 'enhanced'], default='baseline',
                        help='Possession method to render; all three are included in the JSON reports')
    parser.add_argument('--config', default=str(Path(__file__).resolve().parent / 'configs/analysis.json'),
                        help='JSON settings for possession and scene-cut heuristics')
    args = parser.parse_args()
    if args.max_frames < 0 or args.batch_size < 1:
        parser.error('--max_frames must be >= 0 and --batch_size must be >= 1')
    return args

def main():
    args = parse_args()
    settings = json.loads(Path(args.config).read_text(encoding='utf-8'))
    possession_config = PossessionConfig(**settings['possession'])
    gap_seconds = settings['max_interpolation_gap_seconds']
    if not isinstance(gap_seconds, (int, float)) or not math.isfinite(gap_seconds) or gap_seconds < 0:
        raise ValueError('max_interpolation_gap_seconds must be finite and non-negative')
    for key in ('scene_cut_pixel_threshold', 'scene_cut_histogram_threshold'):
        if not isinstance(settings[key], (int, float)) or not math.isfinite(settings[key]) or not 0 <= settings[key] <= 1:
            raise ValueError(f'{key} must be between 0 and 1')
    root = Path(__file__).resolve().parent
    model_paths = [root / path for path in (PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH, COURT_KEYPOINT_DETECTOR_PATH)]
    missing = [str(path) for path in model_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing tutorial weights. Run python download_models.py first:\n' + '\n'.join(missing))
    source = Path(args.input_video).resolve()
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not 0 < fps < 1000:
        raise ValueError(f'Cannot read a valid frame rate from {source}')
    # Never reuse same-length stubs from another video, model, or team configuration.
    signature = [str(source), source.stat().st_size, source.stat().st_mtime_ns,
                 args.max_frames, args.team_1, args.team_2]
    signature += [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in model_paths]
    cache_key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:16]
    args.stub_path = os.path.join(args.stub_path, cache_key)
    read_cache = not args.fresh
    
    # Read Video
    video_frames = read_video(args.input_video, max_frames=args.max_frames or None)
    scene_cuts = detect_scene_cuts(video_frames, settings['scene_cut_pixel_threshold'],
                                  settings['scene_cut_histogram_threshold'])
    print(f'Processing {len(video_frames)} frames at {fps:g} FPS; cache: {args.stub_path}', flush=True)
    
    ## Initialize Tracker
    player_tracker = PlayerTracker(str(model_paths[0]), args.batch_size, args.device)

    # Run Detectors
    player_tracks = player_tracker.get_object_tracks(video_frames,
                                       read_from_stub=read_cache,
                                       stub_path=os.path.join(args.stub_path, 'player_track_stubs.pkl')
                                      )
    del player_tracker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ball_tracker = BallTracker(str(model_paths[1]), args.batch_size, args.device)
    
    raw_ball_tracks = ball_tracker.get_object_tracks(video_frames,
                                                 read_from_stub=read_cache,
                                                 stub_path=os.path.join(args.stub_path, 'ball_track_stubs.pkl')
                                                )
    # Remove Wrong Ball Detections
    baseline_filtered_balls = ball_tracker.remove_wrong_detections(deepcopy(raw_ball_tracks))
    baseline_ball_tracks = ball_tracker.interpolate_ball_positions(baseline_filtered_balls)
    enhanced_filtered_balls = ball_tracker.remove_wrong_detections(deepcopy(raw_ball_tracks), scene_cuts)
    enhanced_ball_tracks = ball_tracker.interpolate_ball_positions(
        enhanced_filtered_balls, max_gap_frames=math.floor(gap_seconds * fps + 1e-9), scene_cuts=scene_cuts)
    del ball_tracker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ## Run KeyPoint Extractor
    court_keypoint_detector = CourtKeypointDetector(str(model_paths[2]), args.batch_size, args.device)
    court_keypoints_per_frame = court_keypoint_detector.get_court_keypoints(video_frames,
                                                    read_from_stub=read_cache,
                                                    stub_path=os.path.join(args.stub_path, 'court_key_points_stub.pkl'))
    del court_keypoint_detector
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
   

    # Assign Player Teams
    team_assigner = TeamAssigner(args.team_1, args.team_2)
    player_assignment = team_assigner.get_player_teams_across_frames(video_frames,
                                                                    player_tracks,
                                                                    read_from_stub=read_cache,
                                                                    stub_path=os.path.join(args.stub_path, 'player_assignment_stub.pkl')
                                                                    )
    del team_assigner

    # Ball Acquisition
    ball_aquisition_detector = BallAquisitionDetector()
    baseline_owners = ball_aquisition_detector.detect_ball_possession(player_tracks, baseline_ball_tracks)
    predictions = {
        'baseline': [prediction(owner, 'controlled' if owner != -1 else 'unknown', reason='tutorial')
                     for owner in baseline_owners],
        'temporal': temporal_ablation(baseline_owners, player_tracks, fps,
                                      possession_config.max_carry_seconds, scene_cuts),
        'enhanced': TemporalPossessionDetector(possession_config).detect(
            player_tracks, enhanced_filtered_balls, fps, scene_cuts),
    }
    ball_aquisition = [row['owner'] for row in predictions[args.method]]
    ball_tracks = enhanced_ball_tracks if args.method == 'enhanced' else baseline_ball_tracks

    # Detect Passes
    pass_and_interception_detector = PassAndInterceptionDetector()
    passes = pass_and_interception_detector.detect_passes(ball_aquisition,player_assignment)
    interceptions = pass_and_interception_detector.detect_interceptions(ball_aquisition,player_assignment)

    # Tactical View
    tactical_view_converter = TacticalViewConverter(
        court_image_path=str(root / 'images/basketball_court.png')
    )

    court_keypoints_per_frame = tactical_view_converter.validate_keypoints(court_keypoints_per_frame)
    tactical_player_positions = tactical_view_converter.transform_players_to_tactical_view(court_keypoints_per_frame,player_tracks)

    # Speed and Distance Calculator
    speed_and_distance_calculator = SpeedAndDistanceCalculator(
        tactical_view_converter.width,
        tactical_view_converter.height,
        tactical_view_converter.actual_width_in_meters,
        tactical_view_converter.actual_height_in_meters
    )
    player_distances_per_frame = speed_and_distance_calculator.calculate_distance(tactical_player_positions)
    player_speed_per_frame = speed_and_distance_calculator.calculate_speed(player_distances_per_frame, fps=fps)

    # Draw output   
    # Initialize Drawers
    player_tracks_drawer = PlayerTracksDrawer()
    ball_tracks_drawer = BallTracksDrawer(show_evidence=args.method == 'enhanced')
    court_keypoint_drawer = CourtKeypointDrawer()
    team_ball_control_drawer = TeamBallControlDrawer()
    frame_number_drawer = FrameNumberDrawer()
    pass_and_interceptions_drawer = PassInterceptionDrawer()
    tactical_view_drawer = TacticalViewDrawer()
    speed_and_distance_drawer = SpeedAndDistanceDrawer()

    ## Draw object Tracks
    output_video_frames = player_tracks_drawer.draw(video_frames, 
                                                    player_tracks,
                                                    player_assignment,
                                                    ball_aquisition)
    output_video_frames = ball_tracks_drawer.draw(output_video_frames, ball_tracks)

    ## Draw KeyPoints
    output_video_frames = court_keypoint_drawer.draw(output_video_frames, court_keypoints_per_frame)

    ## Draw Frame Number
    output_video_frames = frame_number_drawer.draw(output_video_frames)

    # Draw Team Ball Control
    output_video_frames = team_ball_control_drawer.draw(output_video_frames,
                                                        player_assignment,
                                                        ball_aquisition)

    # Draw Passes and Interceptions
    output_video_frames = pass_and_interceptions_drawer.draw(output_video_frames,
                                                             passes,
                                                             interceptions)

    # Speed and Distance Drawer
    output_video_frames = speed_and_distance_drawer.draw(output_video_frames,
                                                         player_tracks,
                                                         player_distances_per_frame,
                                                         player_speed_per_frame
                                                         )

    ## Draw Tactical View
    output_video_frames = tactical_view_drawer.draw(output_video_frames,
                                                    tactical_view_converter.court_image_path,
                                                    tactical_view_converter.width,
                                                    tactical_view_converter.height,
                                                    tactical_view_converter.key_points,
                                                    tactical_player_positions,
                                                    player_assignment,
                                                    ball_aquisition,
                                                    )

    # Save video
    output_video_frames = draw_analysis_status(output_video_frames, predictions[args.method],
                                               ball_tracks, args.method)
    save_video(output_video_frames, args.output_video, fps=fps)
    trace_path, summary_path = write_analysis_report(
        args.output_video, source, fps, player_tracks, player_assignment, raw_ball_tracks,
        enhanced_filtered_balls, ball_tracks, predictions, args.method, scene_cuts, possession_config, settings,
        baseline_balls=baseline_ball_tracks)
    print(f'Saved {len(output_video_frames)} frames to {args.output_video}', flush=True)
    print(f'Frame evidence: {trace_path}\nComparison summary: {summary_path}', flush=True)

if __name__ == '__main__':
    main()
