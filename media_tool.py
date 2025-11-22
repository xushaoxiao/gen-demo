import traceback
from pathlib import Path
from typing import Optional

from moviepy.editor import VideoFileClip, concatenate_videoclips


def merge_videos(
    city_night_video: Optional[str],
    beach_video: Optional[str],
    living_room_video: Optional[str],
) -> Optional[str]:
    """
    Merge multiple video clips into a single video.

    Args:
        city_night_video: Path to city night video file
        beach_video: Path to beach video file
        living_room_video: Path to living room video file

    Returns:
        Path to the merged video file
    """
    if not city_night_video or not beach_video or not living_room_video:
        print("Error: Missing video files for merging")
        return None

    # Check if video files exist
    video_paths = [
        Path(city_night_video),
        Path(beach_video),
        Path(living_room_video),
    ]

    for video_path in video_paths:
        if not video_path.exists():
            print(f"Error: Video file not found: {video_path}")
            return None

    try:
        print("Loading video clips...")
        # Load video clips
        clips = []
        for video_path in video_paths:
            print(f"Loading video: {video_path}")
            clip = VideoFileClip(str(video_path))
            clips.append(clip)

        print("Concatenating videos...")
        # Concatenate videos (sequence them one after another)
        final_clip = concatenate_videoclips(clips, method="compose")

        # Output path
        output_path = Path("gens/videos/final_video.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Writing final video to: {output_path}")
        # Write final video
        final_clip.write_videofile(
            str(output_path),
            fps=24,  # Standard frame rate
            codec="libx264",
            audio_codec="aac",
            temp_audiofile="temp-audio.m4a",
            remove_temp=True,
            verbose=False,
            logger=None,
        )

        # Close clips to free memory
        print("Cleaning up...")
        for clip in clips:
            clip.close()
        final_clip.close()

        print(f"Final video generated successfully: {output_path}")
        return str(output_path)

    except ImportError:
        print(
            "Error: moviepy is not installed. Please install it with: pip install moviepy"
        )
        return None
    except Exception as e:
        print(f"Error generating final video: {e}")
        traceback.print_exc()
        raise
