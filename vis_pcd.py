from pathlib import Path
import argparse
import cv2
import numpy as np
import open3d as o3d


def depth2fgpcd(depth, intrinsic_matrix):
    H, W = depth.shape
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    x = x.reshape(-1)
    y = y.reshape(-1)
    depth = depth.reshape(-1)
    points = np.stack([x, y, np.ones_like(x)], axis=1)
    points = points * depth[:, None]
    points = points @ np.linalg.inv(intrinsic_matrix).T
    return points


def load_camera(episode_data_dir):
    intr = np.load(episode_data_dir / 'calibration' / 'intrinsics.npy').astype(np.float32)
    rvec = np.load(episode_data_dir / 'calibration' / 'rvecs.npy')
    tvec = np.load(episode_data_dir / 'calibration' / 'tvecs.npy')
    R = [cv2.Rodrigues(rvec[i])[0] for i in range(rvec.shape[0])]
    T = [tvec[i, :, 0] for i in range(tvec.shape[0])]
    extrs = np.zeros((len(R), 4, 4)).astype(np.float32)
    for i in range(len(R)):
        extrs[i, :3, :3] = R[i]
        extrs[i, :3, 3] = T[i]
        extrs[i, 3, 3] = 1
    return intr, extrs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_path", type=Path, help="Episode directory path")
    parser.add_argument("--n_cameras", type=int, default=3, help="Number of cameras")
    parser.add_argument("--main_camera_id", type=int, default=2, help="Main camera ID")
    args = parser.parse_args()

    base_path = args.base_path
    n_cameras = args.n_cameras
    main_camera_id = args.main_camera_id

    n_frames = len(list((base_path / f'camera_{main_camera_id}' / 'rgb').glob('*.jpg')))
    print(f'Number of frames: {n_frames}')

    intrs, extrs = load_camera(base_path)

    for frame_id in range(n_frames):
        pts_all = []
        colors_all = []
        for cam_id in range(n_cameras):
            rgb_path = base_path / f'camera_{cam_id}' / 'rgb' / f'{frame_id:06d}.jpg'
            depth_path = base_path / f'camera_{cam_id}' / 'depth' / f'{frame_id:06d}.png'

            color = cv2.imread(str(rgb_path))
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            color = color.astype(np.float32) / 255.0
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) / 1000.0

            pts = depth2fgpcd(depth, intrs[cam_id]).reshape(480, 848, 3)
            depth_mask = np.logical_and(depth > 0.0, depth < 1.5)
            pts = pts[depth_mask].reshape(-1, 3)
            color = color[depth_mask].reshape(-1, 3)

            w2c = extrs[cam_id]
            pts = (np.linalg.inv(w2c) @ np.concatenate(
                [pts, np.ones((pts.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]

            pts_all.append(pts)
            colors_all.append(color)

        pts_all = np.concatenate(pts_all, axis=0)
        colors_all = np.concatenate(colors_all, axis=0)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_all)
        pcd.colors = o3d.utility.Vector3dVector(colors_all)
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        o3d.visualization.draw_geometries([pcd, axis])


if __name__ == "__main__":
    main()