"""Video frame extraction using decord/ffmpeg"""

import base64
import io
import tempfile
from typing import List, Optional
import numpy as np
from pathlib import Path

from app.preprocessing.keyframe import KeyFrame, select_keyframes
from app.preprocessing.quality import assess_image_quality
from app.core.exceptions import InvalidInputError, PreprocessingError
from app.utils.logging import get_logger

logger = get_logger("preprocessing.video")


def decode_base64_video(video_data: str, video_format: str) -> bytes:
    """
    Decode base64 encoded video

    Args:
        video_data: Base64 encoded video data
        video_format: Video format (mp4, avi, etc.)

    Returns:
        Video bytes

    Raises:
        InvalidInputError: If video cannot be decoded
    """
    try:
        video_bytes = base64.b64decode(video_data)
        return video_bytes

    except Exception as e:
        logger.error(f"Failed to decode video: {str(e)}")
        raise InvalidInputError(f"Failed to decode video: {str(e)}")


def extract_frames_decord(
    video_bytes: bytes,
    frame_interval: float = 0.5,
    max_frames: int = 120
) -> List[np.ndarray]:
    """
    Extract frames from video using decord

    Args:
        video_bytes: Video bytes
        frame_interval: Interval between frames in seconds
        max_frames: Maximum number of frames to extract

    Returns:
        List of frame arrays

    Raises:
        PreprocessingError: If frame extraction fails
    """
    try:
        import decord
        from decord import VideoReader, cpu

        # Save to temporary file (decord requires file path)
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(video_bytes)

        try:
            # Load video
            vr = VideoReader(tmp_path, ctx=cpu(0))
            fps = vr.get_avg_fps()
            total_frames = len(vr)
            duration = total_frames / fps

            logger.info(
                f"Video info: {total_frames} frames, {fps:.2f} fps, {duration:.2f}s"
            )

            # Calculate frame indices to extract
            frame_step = int(fps * frame_interval)
            frame_indices = list(range(0, total_frames, frame_step))[:max_frames]

            # Extract frames
            frames = []
            for idx in frame_indices:
                frame = vr[idx].asnumpy()
                frames.append(frame)

            logger.info(f"Extracted {len(frames)} frames from video")

            return frames

        finally:
            # Clean up temporary file
            Path(tmp_path).unlink(missing_ok=True)

    except ImportError:
        logger.warning("decord not available, falling back to ffmpeg")
        return extract_frames_ffmpeg(video_bytes, frame_interval, max_frames)

    except Exception as e:
        logger.error(f"Failed to extract frames with decord: {str(e)}")
        raise PreprocessingError(f"Failed to extract frames: {str(e)}")


def extract_frames_ffmpeg(
    video_bytes: bytes,
    frame_interval: float = 0.5,
    max_frames: int = 120
) -> List[np.ndarray]:
    """
    Extract frames from video using ffmpeg

    Args:
        video_bytes: Video bytes
        frame_interval: Interval between frames in seconds
        max_frames: Maximum number of frames to extract

    Returns:
        List of frame arrays

    Raises:
        PreprocessingError: If frame extraction fails
    """
    try:
        import ffmpeg
        import cv2

        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(video_bytes)

        try:
            # Get video info
            probe = ffmpeg.probe(tmp_path)
            video_info = next(
                s for s in probe['streams'] if s['codec_type'] == 'video'
            )
            fps = eval(video_info['r_frame_rate'])  # e.g., "30/1"
            duration = float(video_info['duration'])

            logger.info(f"Video info: {fps:.2f} fps, {duration:.2f}s")

            # Extract frames at intervals
            frames = []
            timestamp = 0.0

            while timestamp < duration and len(frames) < max_frames:
                try:
                    # Extract frame at timestamp
                    out, _ = (
                        ffmpeg
                        .input(tmp_path, ss=timestamp)
                        .output('pipe:', vframes=1, format='rawvideo', pix_fmt='bgr24')
                        .run(capture_stdout=True, capture_stderr=True, quiet=True)
                    )

                    # Convert to numpy array
                    width = int(video_info['width'])
                    height = int(video_info['height'])
                    frame = np.frombuffer(out, np.uint8).reshape([height, width, 3])

                    frames.append(frame)
                    timestamp += frame_interval

                except Exception as e:
                    logger.warning(f"Failed to extract frame at {timestamp}s: {str(e)}")
                    timestamp += frame_interval
                    continue

            logger.info(f"Extracted {len(frames)} frames from video")

            return frames

        finally:
            # Clean up temporary file
            Path(tmp_path).unlink(missing_ok=True)

    except Exception as e:
        logger.error(f"Failed to extract frames with ffmpeg: {str(e)}")
        raise PreprocessingError(f"Failed to extract frames: {str(e)}")


def process_video(
    video_data: str,
    video_format: str,
    frame_interval: float = 0.5,
    max_frames: int = 120,
    target_keyframes: int = 12,
    min_quality: float = 30.0
) -> List[KeyFrame]:
    """
    Process video into keyframes

    Args:
        video_data: Base64 encoded video data
        video_format: Video format
        frame_interval: Interval between frames in seconds
        max_frames: Maximum frames to extract
        target_keyframes: Target number of keyframes
        min_quality: Minimum quality threshold

    Returns:
        List of selected keyframes

    Raises:
        InvalidInputError: If video is invalid
        PreprocessingError: If processing fails
    """
    # Decode video
    video_bytes = decode_base64_video(video_data, video_format)

    # Auto-adjust frame_interval to cover the full video duration
    try:
        import tempfile
        import decord
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        vr = decord.VideoReader(tmp_path, ctx=decord.cpu(0))
        fps = vr.get_avg_fps()
        duration = len(vr) / fps if fps > 0 else 0
        Path(tmp_path).unlink(missing_ok=True)
        if duration > 0:
            auto_interval = max(0.5, duration / max_frames)
            if auto_interval > frame_interval:
                logger.info(f"Auto frame interval: {auto_interval:.2f}s "
                            f"(video {duration:.1f}s, max_frames={max_frames})")
                frame_interval = auto_interval
    except Exception:
        pass  # keep original frame_interval on probe failure

    # Extract frames
    frames = extract_frames_decord(video_bytes, frame_interval, max_frames)

    if not frames:
        raise InvalidInputError("No frames could be extracted from video")

    # Process frames into keyframes
    keyframes = []
    for idx, frame in enumerate(frames):
        # Assess quality
        quality_info = assess_image_quality(frame)

        # Create keyframe
        keyframe = KeyFrame(
            image=frame,
            frame_id=idx,
            quality_score=quality_info['quality_score'],
            timestamp=idx * frame_interval,
            metadata={
                'blur_score': quality_info['blur_score'],
                'brightness': quality_info['brightness'],
                'contrast': quality_info['contrast']
            }
        )

        keyframes.append(keyframe)

    logger.info(f"Processed {len(keyframes)} frames from video")

    # Select best keyframes
    selected_keyframes = select_keyframes(
        keyframes,
        target_count=target_keyframes,
        min_quality=min_quality
    )

    logger.info(f"Selected {len(selected_keyframes)} keyframes")

    return selected_keyframes
