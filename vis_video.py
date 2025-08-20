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

if __name__ == '__main__':
    
    base_path = '/home/zhangkaifeng/projects/trackdlo-offline/data/20250807_cable_sysid_v3_processed'
    n_episodes = len(glob.glob(f'{base_path}/episode_*/'))
    n_cameras = 3

    for episode_id in range(n_episodes):
        for cam_id in range(n_cameras):
            img_dir = f'{base_path}/episode_{episode_id:04d}/camera_{cam_id}/rgb'
            video_dir = f'{base_path}/episode_{episode_id:04d}_camera_{cam_id}.mp4'
            make_video(Path(img_dir), video_dir, '%06d.jpg', 30)
