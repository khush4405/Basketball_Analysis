"""
A module for reading and writing video files.

This module provides utility functions to load video frames into memory and save
processed frames back to video files, with support for common video formats.
"""

import cv2
import os

def read_video(video_path, max_frames=None):
    """
    Read the selected frames from a video file into memory.

    Args:
        video_path (str): Path to the input video file.
        max_frames (int or None): Stop after this many frames; None reads all frames.

    Returns:
        list: List of video frames as numpy arrays.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    frames = []
    try:
        while max_frames is None or len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Video contains no readable frames: {video_path}")
    return frames

def save_video(ouput_video_frames,output_video_path, fps=24):
    """
    Save a sequence of frames as a video file.

    Creates directories and writes MP4 (mp4v) or AVI (XVID) at the supplied frame rate.

    Args:
        ouput_video_frames (list): List of frames to save.
        output_video_path (str): Path where the video should be saved.
        fps (float): Output frame rate; pass the source FPS to preserve duration.
    """
    # If folder doesn't exist, create it
    if not ouput_video_frames:
        raise ValueError("Cannot save an empty video")
    os.makedirs(os.path.dirname(output_video_path) or '.', exist_ok=True)

    codec = 'mp4v' if output_video_path.lower().endswith('.mp4') else 'XVID'
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (ouput_video_frames[0].shape[1], ouput_video_frames[0].shape[0]))
    if not out.isOpened():
        raise ValueError(f"Cannot create output video: {output_video_path}")
    try:
        for frame in ouput_video_frames:
            out.write(frame)
    finally:
        out.release()
