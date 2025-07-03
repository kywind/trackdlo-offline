import cv2      # pip install opencv-python
import os
import argparse

def extract_frames(video_path: str,
                   output_dir: str,
                   prefix: str = "frame",
                   zero_pad: int = 6) -> None:
    """Write each frame of *video_path* to *output_dir* as prefix_XXXXXX.jpg."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_path}")

    os.makedirs(output_dir, exist_ok=True)

    fps    = cap.get(cv2.CAP_PROP_FPS)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] FPS ≈ {fps:.2f},  total frames = {total}")

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break                          # End of video
        filename = f"{prefix}_{idx:0{zero_pad}d}.jpg"
        cv2.imwrite(os.path.join(output_dir, filename), frame)
        idx += 1

    cap.release()
    print(f"[INFO] Saved {idx} frames to “{output_dir}”")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract frames from an MP4 and save them as JPG images.")
    parser.add_argument("video",  help="Path to input .mp4 file")
    parser.add_argument("output", help="Directory to store extracted frames")
    parser.add_argument("--prefix", default="frame",
                        help="Filename prefix (default: frame)")
    parser.add_argument("--pad", type=int, default=6,
                        help="Zero-padding width (default: 6 → frame_000001.jpg)")
    args = parser.parse_args()

    extract_frames(args.video, args.output, args.prefix, args.pad)