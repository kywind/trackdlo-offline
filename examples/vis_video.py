import argparse
from pathlib import Path
import subprocess
import glob


def make_video(
        image_root: Path,
        video_path: Path,
        image_pattern: str = '%04d.png',
        frame_rate: int = 10):

    subprocess.run([
        'ffmpeg',
        '-y',
        '-hide_banner',
        '-loglevel', 'error',
        '-framerate', str(frame_rate),
        '-i', str(image_root / image_pattern),
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        str(video_path)
    ])


def main():
    parser = argparse.ArgumentParser(description="Create videos from image sequences using ffmpeg.")

    parser.add_argument("base_path", type=str,
                        help="Base directory containing episode_* folders.")
    parser.add_argument("--n_cameras", type=int, default=3,
                        help="Number of cameras per episode (default: 3).")
    parser.add_argument("--image_pattern", type=str, default="%06d.jpg",
                        help="Image filename pattern (default: %%06d.jpg).")
    parser.add_argument("--frame_rate", type=int, default=30,
                        help="Frame rate for the output video (default: 30).")

    args = parser.parse_args()

    base_path = Path(args.base_path)
    n_episodes = len(glob.glob(f'{base_path}/episode_*/'))

    for episode_id in range(n_episodes):
        for cam_id in range(args.n_cameras):
            img_dir = base_path / f'episode_{episode_id:04d}' / f'camera_{cam_id}' / 'rgb'
            video_path = base_path / f'episode_{episode_id:04d}_camera_{cam_id}.mp4'
            make_video(img_dir, video_path, args.image_pattern, args.frame_rate)


if __name__ == '__main__':
    main()
