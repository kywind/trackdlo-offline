from pathlib import Path
import numpy as np
import cv2
import json
import open3d as o3d
import os
import time
import math

from run import make_video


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


def get_camera_custom(center=(0, 0, -0.1), distance=0.8, azimuth=160.0, elevation=20):
    target = np.array(center)
    theta = 90 + azimuth
    z = distance * math.sin(math.radians(-elevation))
    y = math.cos(math.radians(theta)) * distance * math.cos(math.radians(-elevation))
    x = math.sin(math.radians(theta)) * distance * math.cos(math.radians(-elevation))
    origin = target + np.array([x, y, z])
    
    look_at = target - origin
    look_at /= np.linalg.norm(look_at)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(look_at, up)
    up = np.cross(right, look_at)
    w2c = np.eye(4)
    w2c[:3, 0] = -right
    w2c[:3, 1] = up
    w2c[:3, 2] = look_at
    w2c[:3, 3] = origin
    w2c = np.linalg.inv(w2c)
    w = 848
    h = 480
    intr = np.array(
        [[w / 2 * 1.0, 0., w / 2],
        [0., w / 2 * 1.0, h / 2],
        [0., 0., 1.]],
    )
    return {
        'w': w,
        'h': h,
        'intr': intr,
        'w2c': w2c,
    }


# TODO: hardcoded, to transform everything saved in board frame (by run.py) to base frame
cam_to_base = np.array([
    [-0.024842,  0.739324, -0.672891,  0.834982],
    [ 0.999691,  0.017805, -0.017344,  0.048634],
    [-0.000842, -0.673114, -0.739538,  0.476852],
    [ 0.,        0.,        0.,        1.      ]
])  # cam2base
base_to_cam = np.linalg.inv(cam_to_base)  # base2cam


base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/data/20250801_cable_sysid_v2_processed/episode_0001')
save_base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/result/result-20250801_cable_sysid_v2_processed-episode_0001')
n_cameras = 3
main_camera_id = 2

n_frames = len(list((base_path / f'camera_{main_camera_id}' / 'rgb').glob('*.jpg')))
print(f'Number of frames: {n_frames}')

intrs, extrs = load_camera(base_path)

board_to_cam = extrs[1]
cam_to_board = np.linalg.inv(board_to_cam)
base_to_board = cam_to_board @ base_to_cam

for frame_id in range(n_frames):

    vis_all_pts = False
    if vis_all_pts:
        pts_all = []
        colors_all = []
        for cam_id in range(n_cameras):
            rgb_path = base_path / f'camera_{cam_id}' / 'rgb' / f'{frame_id:06d}.jpg'
            depth_path = base_path / f'camera_{cam_id}' / 'depth' / f'{frame_id:06d}.png'

            color = cv2.imread(rgb_path)
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            color = color.astype(np.float32) / 255.0
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED) / 1000.0
            pts = depth2fgpcd(
                depth,
                intrs[cam_id]
            )
            pts = pts.reshape(480, 848, 3)
            depth_mask = np.logical_and(depth > 0.0, depth < 1.5)
            pts = pts[depth_mask]  # filter out invalid points
            pts = pts.reshape(-1, 3)

            color = color[depth_mask]
            color = color.reshape(-1, 3)  # (N, 3)

            w2c = extrs[cam_id]
            pts = (np.linalg.inv(w2c) @ np.concatenate([pts, np.ones((pts.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]  # (N, 3)
            pts = pts.reshape(-1, 3)
            pts_all.append(pts)
            colors_all.append(color)
            # import ipdb; ipdb.set_trace()

    with open(base_path / 'robot' / f'{frame_id:06d}.json', 'r') as f:
            robot_data = json.load(f)

    fingertip_to_base = np.array(robot_data['obs.fingertip2base'])
    wrist_to_base = np.array(robot_data['obs.ee2base'])

    # lift the fingertip up a bit
    fingertip_to_base = fingertip_to_base.copy()
    actual_length = 0.155
    fingertip_to_base[:3, 3] = wrist_to_base[:3, 3] * (0.175 - actual_length) / 0.175 + fingertip_to_base[:3, 3] * actual_length / 0.175

    fingertip_to_board = base_to_board @ fingertip_to_base

    fingertip = fingertip_to_board[:3, 3]
    fingertip_orientation = fingertip_to_board[:3, :3]
    # fingertip_x_axis = np.array([1, 0, 0]) @ fingertip_orientation.T
    fingertip_orientation = fingertip_orientation @ np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]])  # align with the robot's coordinate system

    # draw an arrow
    arrow_length = 0.1
    arrow_start = fingertip
    # arrow_end = fingertip + arrow_length * fingertip_x_axis
    # arrow_points = np.array([arrow_start, arrow_end])
    # arrow_colors = np.array([[1, 0, 0], [1, 0, 0]])  # red color for the arrow
    arrow_pcd = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.005,
        cone_radius=0.01,
        cylinder_height=arrow_length * 0.8,
        cone_height=arrow_length * 0.2,
        resolution=20
    )
    arrow_pcd.translate(arrow_start)
    arrow_pcd.rotate(fingertip_orientation, center=arrow_start)

    if vis_all_pts:
        pts_all = np.concatenate(pts_all, axis=0)
        colors_all = np.concatenate(colors_all, axis=0)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_all)
        pcd.colors = o3d.utility.Vector3dVector(colors_all)
        # o3d.io.write_point_cloud(f'pcds/pcd_{frame_id}.ply', pcd)
        o3d.visualization.draw_geometries([pcd, arrow_pcd])

    camera_meta = get_camera_custom(center=(0, 0, -0.2), distance=0.5, azimuth=90.0, elevation=40)
    intr_vis = camera_meta['intr']
    extr_vis = camera_meta['w2c']

    do_vis = True
    if do_vis and frame_id == 0:
        os.makedirs(save_base_path / 'pcds_vis_3d_with_robot', exist_ok=True)
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        nodes = o3d.io.read_triangle_mesh(f'{str(save_base_path)}/pcds/nodes_000000.ply')
        pcd = o3d.io.read_point_cloud(f'{str(save_base_path)}/pcds/pcd_000000.ply')
        vis.add_geometry(nodes)
        vis.add_geometry(pcd)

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
        # capture frame
        vis.capture_screen_image(f'{str(save_base_path)}/pcds_vis_3d_with_robot/{frame_id:06d}.jpg', do_render=True)

    elif do_vis:
        nodes = o3d.io.read_triangle_mesh(f'{str(save_base_path)}/pcds/nodes_{frame_id:06d}.ply')
        pcd = o3d.io.read_point_cloud(f'{str(save_base_path)}/pcds/pcd_{frame_id:06d}.ply')
        vis.clear_geometries()
        vis.add_geometry(mesh)
        vis.add_geometry(nodes)
        vis.add_geometry(pcd)
        ctr = vis.get_view_control()
        camera_params = ctr.convert_to_pinhole_camera_parameters() 
        camera_params.extrinsic = extr_vis
        ctr.convert_from_pinhole_camera_parameters(camera_params)
        vis.poll_events()
        vis.update_renderer()
        # capture frame
        vis.capture_screen_image(f'{str(save_base_path)}/pcds_vis_3d_with_robot/{frame_id:06d}.jpg', do_render=True)
    
    make_video(
        image_root=save_base_path / 'pcds_vis_3d_with_robot',
        video_path=save_base_path / 'pcds_vis_3d_with_robot.mp4',
        image_pattern='%06d.jpg',
        frame_rate=30
    )


