from pathlib import Path
import numpy as np
import cv2
import json
import open3d as o3d
import os
import time
import math
import argparse

from vis_video import make_video
from run import load_camera, get_camera_custom


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base_path", type=Path, help="Episode directory (e.g., .../episode_0001)")
    parser.add_argument("save_base_path", type=Path, help="Output directory for results")
    parser.add_argument("--n_cameras", type=int, default=3, help="Number of cameras (default: 3)")
    parser.add_argument("--main_camera_id", type=int, default=2, help="Main camera ID (default: 2)")
    parser.add_argument("--gripper_length", type=float, default=0.155, help="actual gripper finger z offset from the wrist")
    parser.add_argument("--base_to_board_path", type=str, default="data/base_to_board.json")
    args = parser.parse_args()

    base_path = args.base_path
    save_base_path = args.save_base_path
    n_cameras = args.n_cameras
    main_camera_id = args.main_camera_id
    gripper_length = args.gripper_length

    n_frames = len(list((base_path / f'camera_{main_camera_id}' / 'rgb').glob('*.jpg')))
    print(f'Number of frames: {n_frames}')

    with open(args.base_to_board_path, 'r') as f:
        base_to_board = json.load(f)
    base_to_board = np.array(base_to_board['base_to_board']).astype(np.float32).reshape(4, 4)

    for frame_id in range(n_frames):
        with open(base_path / 'robot' / f'{frame_id:06d}.json', 'r') as f:
            robot_data = json.load(f)

        fingertip_to_base = np.array(robot_data['obs.fingertip2base'])
        wrist_to_base = np.array(robot_data['obs.ee2base'])

        # adjust fingertip pose with new gripper length
        fingertip_to_base = fingertip_to_base.copy()
        fingertip_to_base[:3, 3] = (
            wrist_to_base[:3, 3] * (0.175 - gripper_length) / 0.175
            + fingertip_to_base[:3, 3] * gripper_length / 0.175
        )

        fingertip_to_board = base_to_board @ fingertip_to_base

        fingertip = fingertip_to_board[:3, 3]
        fingertip_orientation = fingertip_to_board[:3, :3]
        fingertip_orientation = fingertip_orientation @ np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]])

        # draw an arrow
        arrow_length = 0.1
        arrow_start = fingertip
        arrow_pcd = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.005,
            cone_radius=0.01,
            cylinder_height=arrow_length * 0.8,
            cone_height=arrow_length * 0.2,
            resolution=20
        )
        arrow_pcd.translate(arrow_start)
        arrow_pcd.rotate(fingertip_orientation, center=arrow_start)

        camera_meta = get_camera_custom(center=(0, 0, -0.2), distance=0.5, azimuth=90.0, elevation=40)
        intr_vis = camera_meta['intr']
        extr_vis = camera_meta['w2c']

        if frame_id == 0:
            os.makedirs(save_base_path / 'pcds_vis_3d_with_robot', exist_ok=True)
            vis = o3d.visualization.Visualizer()
            vis.create_window()
            nodes = o3d.io.read_triangle_mesh(f'{str(save_base_path)}/pcds/nodes_000000.ply')
            pcd = o3d.io.read_point_cloud(f'{str(save_base_path)}/pcds/pcd_000000.ply')
            vis.add_geometry(nodes)
            vis.add_geometry(pcd)
            vis.add_geometry(arrow_pcd)

            mesh = o3d.geometry.TriangleMesh.create_box(width=1, height=1, depth=0.01)
            mesh = mesh.translate([-0.5, -0.5, 0])
            mesh.compute_vertex_normals()
            mesh.paint_uniform_color([0.8, 0.8, 0.8])
            vis.add_geometry(mesh)

            ctr = vis.get_view_control()
            camera_params = ctr.convert_to_pinhole_camera_parameters()
            camera_params.extrinsic = extr_vis
            ctr.convert_from_pinhole_camera_parameters(camera_params)
            vis.poll_events()
            vis.update_renderer()
            vis.poll_events()
            time.sleep(1.0)
            vis.capture_screen_image(f'{str(save_base_path)}/pcds_vis_3d_with_robot/{frame_id:06d}.jpg', do_render=True)

        else:
            nodes = o3d.io.read_triangle_mesh(f'{str(save_base_path)}/pcds/nodes_{frame_id:06d}.ply')
            pcd = o3d.io.read_point_cloud(f'{str(save_base_path)}/pcds/pcd_{frame_id:06d}.ply')
            vis.clear_geometries()
            vis.add_geometry(mesh)
            vis.add_geometry(nodes)
            vis.add_geometry(pcd)
            vis.add_geometry(arrow_pcd)
            ctr = vis.get_view_control()
            camera_params = ctr.convert_to_pinhole_camera_parameters()
            camera_params.extrinsic = extr_vis
            ctr.convert_from_pinhole_camera_parameters(camera_params)
            vis.poll_events()
            vis.update_renderer()
            vis.capture_screen_image(f'{str(save_base_path)}/pcds_vis_3d_with_robot/{frame_id:06d}.jpg', do_render=True)

        make_video(
            image_root=save_base_path / 'pcds_vis_3d_with_robot',
            video_path=save_base_path / 'pcds_vis_3d_with_robot.mp4',
            image_pattern='%06d.jpg',
            frame_rate=30
        )


if __name__ == "__main__":
    main()
