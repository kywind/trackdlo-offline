from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import struct
import time
import cv2
import numpy as np
from PIL import Image
import torch
import open3d as o3d
import scipy
import subprocess
import glob
import os
import shutil
import pickle as pkl
import math
import json

from utils import extract_connected_skeleton
from trackdlo_tracker import Tracker
from trackdlo_state import TrackerState
from segmentation import SegmentationModel, depth2fgpcd, get_mask_raw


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


def initialize(rgb_path, depth_path, state, video_path):

    print("Initializing...")

    image = Image.open(rgb_path)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED) / 1000.0

    depth_mask = np.logical_and(depth > 0.0, depth < 1.5)

    bbox_mask = get_mask_raw(depth, state.proj_matrix[:3, :3], state.extr, state.bbox)
    depth_mask = np.logical_and(depth_mask, bbox_mask)

    # Normalize to [0, 1] for visualization
    depth_clipped = depth.copy()
    depth_clipped[depth_clipped > 1.5] = 1.5
    depth_normalized = (depth_clipped - np.min(depth_clipped)) / (np.max(depth_clipped) - np.min(depth_clipped) + 1e-8)

    # TODO
    vis_init = False

    if vis_init:
        depth_vis = (depth_normalized * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
        cv2.imshow("Depth", depth_colored)
        while True:
            key = cv2.waitKey(10)
            if key == 27:  # escape
                cv2.destroyAllWindows()
                break

    assert state.segmentation_model is not None
    masks, objects, input_boxes = state.segmentation_model.segment(image, depth=depth, intr=state.proj_matrix[:3, :3], extr=state.extr, bbox=state.bbox, text_prompts=state.text_prompts)
    mask = masks[0, 0].astype(np.uint8) * 255  # (H, W)
    mask = cv2.cvtColor(mask.copy(), cv2.COLOR_GRAY2BGR)

    mask = np.logical_and(mask > 0, depth_mask[:, :, None]).astype(np.uint8) * 255

    if vis_init:
        depth_mask_vis = cv2.addWeighted(depth_colored, 0.5, (depth_mask[:, :, None].repeat(3, axis=2) * 255).astype(np.uint8), 0.5, 0)
        cv2.imshow("Depth Mask", depth_mask_vis)
        while True:
            key = cv2.waitKey(10)
            if key == 27:  # escape
                cv2.destroyAllWindows()
                break

        image_vis = np.array(image)
        image_vis = cv2.cvtColor(image_vis, cv2.COLOR_RGB2BGR)
        depth_mask_vis = cv2.addWeighted(image_vis, 0.5, (depth_mask[:, :, None].repeat(3, axis=2) * 255).astype(np.uint8), 0.5, 0)
        cv2.imshow("Depth Mask on RGB", depth_mask_vis)
        while True:
            key = cv2.waitKey(10)
            if key == 27:  # escape
                cv2.destroyAllWindows()
                break

        mask_vis = cv2.addWeighted(image_vis, 0.5, mask, 0.5, 0)
        cv2.imshow("Final Mask", mask_vis)
        while True:
            key = cv2.waitKey(10)
            if key == 27:  # escape
                cv2.destroyAllWindows()
                break

    # returns the pixel coord of points (in order). a list of lists
    img_scale = 1
    extracted_chains = extract_connected_skeleton(visualize_process=vis_init, mask=mask, img_scale=img_scale, seg_length=8, max_curvature=25)

    all_pixel_coords = []
    for chain in extracted_chains:
        all_pixel_coords += chain
    print('Finished extracting chains.')

    all_pixel_coords = np.array(all_pixel_coords) * img_scale
    all_pixel_coords = np.flip(all_pixel_coords, 1)

    pc_z = depth[tuple(map(tuple, all_pixel_coords.T))]

    f = state.proj_matrix[0, 0]
    cx = state.proj_matrix[0, 2]
    cy = state.proj_matrix[1, 2]
    pixel_x = all_pixel_coords[:, 1]
    pixel_y = all_pixel_coords[:, 0]

    pc_x = (pixel_x - cx) * pc_z / f
    pc_y = (pixel_y - cy) * pc_z / f
    extracted_chains_3d = np.vstack((pc_x, pc_y))
    extracted_chains_3d = np.vstack((extracted_chains_3d, pc_z))
    extracted_chains_3d = extracted_chains_3d.T

    print('Finished converting pixel coords to 3D.')

    # do not include those without depth values
    extracted_chains_3d = extracted_chains_3d[((extracted_chains_3d[:, 0] != 0) | (extracted_chains_3d[:, 1] != 0) | (extracted_chains_3d[:, 2] != 0))]

    print('Number of points after filtering:', len(extracted_chains_3d))

    tck, u = scipy.interpolate.splprep(extracted_chains_3d.T, s=0.001)
    # 1st fit, less points
    u_fine = np.linspace(0, 1, 300) # <-- num fit points
    x_fine, y_fine, z_fine = scipy.interpolate.splev(u_fine, tck)
    spline_pts = np.vstack((x_fine, y_fine, z_fine)).T

    # 2nd fit, higher accuracy
    num_true_pts = int(np.sum(np.sqrt(np.sum(np.square(np.diff(spline_pts, axis=0)), axis=1))) * 1000)
    u_fine = np.linspace(0, 1, num_true_pts) # <-- num true points
    x_fine, y_fine, z_fine = scipy.interpolate.splev(u_fine, tck)
    spline_pts = np.vstack((x_fine, y_fine, z_fine)).T
    total_spline_len = np.sum(np.sqrt(np.sum(np.square(np.diff(spline_pts, axis=0)), axis=1)))

    init_nodes = spline_pts[np.linspace(0, num_true_pts-1, state.num_of_nodes).astype(int)]

    print('Number of nodes:', len(init_nodes))

    return init_nodes


def initialize_new(extracted_chains_3d, state, video_path):

    print("Initializing (New)...")

    # do not include those without depth values
    extracted_chains_3d = extracted_chains_3d[((extracted_chains_3d[:, 0] != 0) | (extracted_chains_3d[:, 1] != 0) | (extracted_chains_3d[:, 2] != 0))]

    print('Number of points after filtering:', len(extracted_chains_3d))

    tck, u = scipy.interpolate.splprep(extracted_chains_3d.T, s=0.001)
    # 1st fit, less points
    u_fine = np.linspace(0, 1, 300) # <-- num fit points
    x_fine, y_fine, z_fine = scipy.interpolate.splev(u_fine, tck)
    spline_pts = np.vstack((x_fine, y_fine, z_fine)).T

    # 2nd fit, higher accuracy
    num_true_pts = int(np.sum(np.sqrt(np.sum(np.square(np.diff(spline_pts, axis=0)), axis=1))) * 1000)
    u_fine = np.linspace(0, 1, num_true_pts) # <-- num true points
    x_fine, y_fine, z_fine = scipy.interpolate.splev(u_fine, tck)
    spline_pts = np.vstack((x_fine, y_fine, z_fine)).T
    total_spline_len = np.sum(np.sqrt(np.sum(np.square(np.diff(spline_pts, axis=0)), axis=1)))

    init_nodes = spline_pts[np.linspace(0, num_true_pts-1, state.num_of_nodes).astype(int)]

    print('Number of nodes:', len(init_nodes))

    return init_nodes


def build_point_cloud(mask: np.ndarray,
                      depth: np.ndarray,
                      rgb: np.ndarray,
                      proj: np.ndarray) -> o3d.geometry.PointCloud:
    """
    Re-creates the inner loop that turned every masked pixel into a 3-D point.
    Returns an Open3D point cloud (N points, RGB colours).
    """
    fx, fy = proj[0, 0], proj[1, 1]
    cx, cy = proj[0, 2], proj[1, 2]

    idxs = np.transpose(np.nonzero(mask))          # (N, 2) pixels (row, col)
    if idxs.size == 0:
        return o3d.geometry.PointCloud()

    z = depth[idxs[:, 0], idxs[:, 1]].astype(np.float32)  # metres
    x = (idxs[:, 1] - cx) * z / fx
    y = (idxs[:, 0] - cy) * z / fy

    pts = np.column_stack((x, y, z))
    colors = rgb[idxs[:, 0], idxs[:, 1]][:, ::-1] / 255.0  # BGR→RGB, [0,1]

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(pts)
    pc.colors = o3d.utility.Vector3dVector(colors)
    return pc


def voxel_down_sample(pc: o3d.geometry.PointCloud,
                      leaf: float) -> o3d.geometry.PointCloud:
    """One-liner wrapper over Open3D's voxel grid filter."""
    return pc.voxel_down_sample(voxel_size=leaf)



def tracker_rollout(pc: o3d.geometry.PointCloud,
                    rgb: np.ndarray,
                    mask: np.ndarray,
                    depth: np.ndarray,
                    state: TrackerState,
                    base_path: Path,
                    save_base_path: Path,
                    frame_id: int) -> Dict[str, Any]:
    """
    Port of the huge C++ `Callback`.  Returns a dict collecting everything the
    ROS version *published* so callers can decide what to do (log, save,
    visualise, …).

    * rgb  - uint8 HxWx3,  BGR like OpenCV
    * depth - uint16 HxW,  millimetres
    * state - persistent object (modified in-place!)
    """

    # ------------------------------------------------------------------ #
    # SECOND PASS:  real work once we are initialised
    # ------------------------------------------------------------------ #
    results: Dict[str, Any] = dict()

    # -- 1.  Segmentation ------------------------------------------- #
    # pass

    # Optional occlusion mask (if user called some `update_opencv_mask`)
    # if state.updated_opencv_mask and state.occlusion_mask is not None:
    #     occ_gray = cv2.cvtColor(state.occlusion_mask, cv2.COLOR_BGR2GRAY)
    #     mask = cv2.bitwise_and(mask, occ_gray)

    # -- 2.  Build → down-sample → numpy array ------------------------
    # pc = build_point_cloud(mask, depth, rgb, state.proj_matrix)
    pc_down = voxel_down_sample(pc, state.downsample_leaf)
    X = np.asarray(pc_down.points)                     # (M, 3) float64

    # -- 3.  Visibility tests ----------------------------------------
    Y = state.Y                                       # (N, 3)
    if Y.size == 0 or X.size == 0:
        import ipdb; ipdb.set_trace()
        return None

    # KD-Trees are far faster than the O(N×M) loops in C++
    kd_x = scipy.spatial.cKDTree(X)
    kd_y = scipy.spatial.cKDTree(Y)

    print(Y.min(axis=0), Y.max(axis=0))

    # shortest distance from every node→point and point→node
    d_node2pt, idx_node = kd_x.query(Y)               # (N,), (N,)
    d_pt2node, idx_pt = kd_y.query(X)                 # (M,), (M,)
    print(d_node2pt.max())

    visible_nodes = np.where(d_node2pt <= state.visibility_threshold)[0]
    visible_nodes = visible_nodes.tolist()

    invisible_nodes = np.where(d_node2pt > state.visibility_threshold)[0]
    invisible_nodes = invisible_nodes.tolist()
    print(invisible_nodes)

    # extend minor gaps exactly like the C++ inner loop ----------------
    visible_ext: List[int] = []
    for i in range(len(visible_nodes) - 1):
        visible_ext.append(visible_nodes[i])
        if abs(state.geodesic_node_coord[visible_nodes[i + 1]] -
                state.geodesic_node_coord[visible_nodes[i]]) <= state.d_vis:
            visible_ext.extend(
                range(visible_nodes[i] + 1, visible_nodes[i + 1])
            )
    visible_ext.append(visible_nodes[-1])

    # -- 4.  One tracking step ----------------------------------------
    # t0_algo = time.perf_counter()
    state.tracker.tracking_step(X, visible_nodes, visible_ext)
    state.Y = state.tracker.get_tracking_result()
    guide_nodes = state.tracker.get_guide_nodes()
    priors = state.tracker.get_correspondence_pairs()
    # state.algo_total += (time.perf_counter() - t0_algo) * 1000.0

    # -- 5.  Visualisation (tracking overlay) -------------------------
    proj = state.proj_matrix
    ones = np.ones((state.Y.shape[0], 1))
    nodes_h = np.hstack([state.Y, ones])              # N×4

    # world frame to camera frame
    nodes_h = (state.w2c @ nodes_h.T).T       # N×4

    img_coords = (proj @ nodes_h.T).T                 # N×3

    img_coords_xy = (img_coords[:, :2] / img_coords[:, 2:3]).astype(int)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # OpenCV BGR → RGB
    tracking_img = (0.5 * rgb + 0.5 * cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                    ).astype(np.uint8)

    idx_sorted = np.argsort(np.linalg.norm(state.Y[:-1] + state.Y[1:], axis=1))
    idx_sorted = idx_sorted[::-1]                     # far → near

    for i in idx_sorted:
        p1 = tuple(img_coords_xy[i])
        p2 = tuple(img_coords_xy[i + 1])

        if i in visible_nodes:
            point_col, line_col = (0, 150, 255), (0, 255, 0)
        else:
            point_col = (0, 0, 255)
            line_col = (0, 0, 255) if (i + 1) not in visible_nodes else (0, 255, 0)

        cv2.line(tracking_img, p1, p2, line_col, 5)
        cv2.circle(tracking_img, p1, 7, point_col, -1)
        cv2.circle(tracking_img, p2, 7,
                    (0, 150, 255) if (i + 1) in visible_nodes else (0, 0, 255),
                    -1)

    # -- 6.  Pack results ---------------------------------------------
    results.update({
        "tracking_img": tracking_img,
        "filtered_pc": pc_down,
        "result_nodes": state.Y,               # (N, 3) ndarray
        "guide_nodes": guide_nodes,            # whatever shape you return
        "corr_priors": priors,
        "visible_nodes": visible_nodes,
    })

    vis = True
    if vis:
        # create sphere set with nodes
        spheres = None
        for i in range(state.Y.shape[0]):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
            sphere.translate(state.Y[i])
            sphere.paint_uniform_color([1, 0, 0])
            if spheres is None:
                spheres = sphere
            else:
                spheres += sphere
        o3d.io.write_triangle_mesh(f'{str(save_base_path)}/pcds/nodes_{frame_id:06d}.ply', spheres)
        o3d.io.write_point_cloud(f'{str(save_base_path)}/pcds/pcd_{frame_id:06d}.ply', pc_down)

        # robot
        with open(base_path / 'robot' / f'{frame_id:06d}.json', 'r') as f:
            robot_data = json.load(f)
        
        fingertip_to_base = np.array(robot_data['obs.fingertip2base'])
        wrist_to_base = np.array(robot_data['obs.ee2base'])

        fingertip_to_base = fingertip_to_base.copy()
        actual_length = 0.155
        fingertip_to_base[:3, 3] = wrist_to_base[:3, 3] * (0.175 - actual_length) / 0.175 + fingertip_to_base[:3, 3] * actual_length / 0.175

        cam_to_base = np.array([
            [-0.024842,  0.739324, -0.672891,  0.834982],
            [ 0.999691,  0.017805, -0.017344,  0.048634],
            [-0.000842, -0.673114, -0.739538,  0.476852],
            [ 0.,        0.,        0.,        1.      ]
        ])  # cam2base
        base_to_cam = np.linalg.inv(cam_to_base)  # base2cam
        intrs, extrs = load_camera(base_path)
        board_to_cam = extrs[1]
        cam_to_board = np.linalg.inv(board_to_cam)
        base_to_board = cam_to_board @ base_to_cam
        fingertip_to_board = base_to_board @ fingertip_to_base

        fingertip = fingertip_to_board[:3, 3]
        fingertip_orientation = fingertip_to_board[:3, :3]
        # fingertip_x_axis = np.array([1, 0, 0]) @ fingertip_orientation.T
        fingertip_orientation = fingertip_orientation @ np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]])  # align with the robot's coordinate system

        res = {
            'robot_fingertip': fingertip,
            'robot_fingertip_orientation': fingertip_orientation,
            'nodes': state.Y,
            'point_cloud': np.asarray(pc_down.points),
            'point_cloud_colors': np.asarray(pc_down.colors),
            'visible_nodes': visible_nodes,
        }
        np.savez_compressed(f'{str(save_base_path)}/results/{frame_id:06d}.npz', **res)

    return results, state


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



def main(params):
    state = TrackerState(params)

    state.text_prompts = 'white cable.'  # text prompts for segmentation

    base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/data/20250807_cable_sysid_v3_processed/episode_0002')
    save_base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/result/result-20250807_cable_sysid_v3_processed-episode_0002')
    n_cameras = 3
    main_camera_id = 2
    do_full_video_segmentation = True  # TODO True on first run

    main_rgb_path = base_path / f'camera_{main_camera_id}' / 'rgb' / '000000.jpg'
    main_depth_path = base_path / f'camera_{main_camera_id}' / 'depth' / '000000.png'

    n_frames = len(list((base_path / f'camera_{main_camera_id}' / 'rgb').glob('*.jpg')))
    print(f'Number of frames: {n_frames}')

    intrs, extrs = load_camera(base_path)
    intr = intrs[main_camera_id]
    extr = extrs[main_camera_id]
    bbox = np.array([
        [-2, 0.25],  # x min, x max  # TODO hardcoded cable holder position
        [-2, 2],  # y min, y max
        [-2, 2]   # z min, z max
    ]).astype(float)

    seg_model = SegmentationModel()

    # register perception model
    state.segmentation_model = seg_model
    state.extr = extr
    state.bbox = bbox
    state.proj_matrix = np.concatenate([intr, np.zeros((3, 1))], axis=1)  # 3×3
    state.w2c = extr.copy()  # 4×4

    print("Initializing...")

    use_new_init = False  # new initialization method is not so good yet
    if use_new_init or do_full_video_segmentation:
        pts_all = []
        colors_all = []
        for cam_id in range(n_cameras):
            rgb_path = base_path / f'camera_{cam_id}' / 'rgb' / '000000.jpg'
            depth_path = base_path / f'camera_{cam_id}' / 'depth' / '000000.png'

            image = Image.open(rgb_path)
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

            bbox_mask = get_mask_raw(depth, intrs[cam_id], extrs[cam_id], bbox)
            depth_mask = np.logical_and(depth_mask, bbox_mask)

            assert state.segmentation_model is not None
            masks, objects, input_boxes = state.segmentation_model.segment(image, depth=depth, intr=state.proj_matrix[:3, :3], extr=state.extr, bbox=state.bbox, text_prompts=state.text_prompts)
            mask = masks[0, 0].astype(np.uint8) * 255  # (H, W)
            depth_mask = np.logical_and(depth_mask, mask > 0)  # (H, W)

            os.makedirs(f'{str(save_base_path)}/init_mask', exist_ok=True)
            cv2.imwrite(f'{str(save_base_path)}/init_mask/cam_{cam_id}.png', mask)  # save mask

            pts = pts[depth_mask]  # filter out invalid points
            pts = pts.reshape(-1, 3)

            color = color[depth_mask]
            color = color.reshape(-1, 3)  # (N, 3)

            w2c = extrs[cam_id]
            pts = (np.linalg.inv(w2c) @ np.concatenate([pts, np.ones((pts.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]  # (N, 3)
            pts = pts.reshape(-1, 3)
            pts_all.append(pts)
            colors_all.append(color)

            # segment the video
            if do_full_video_segmentation:
                video_path = base_path / f'camera_{cam_id}' / 'rgb'
                rgb_paths = sorted(glob.glob(str(video_path / '*.jpg')))
                save_dir_mask = Path(f'{str(save_base_path)}/mask_cam_{cam_id}')
                save_dir_mask_vis = Path(f'{str(save_base_path)}/mask_vis_cam_{cam_id}')
                if save_dir_mask.exists():
                    shutil.rmtree(save_dir_mask)
                if save_dir_mask_vis.exists():
                    shutil.rmtree(save_dir_mask_vis)
                os.makedirs(save_dir_mask, exist_ok=True)
                os.makedirs(save_dir_mask_vis, exist_ok=True)
                state.segmentation_model.segment_video(mask, objects, input_boxes, video_path, rgb_paths, save_dir_mask, save_dir_mask_vis)

        if use_new_init:
            pts_all = np.concatenate(pts_all, axis=0)
            colors_all = np.concatenate(colors_all, axis=0)
            init_nodes = initialize_new(pts_all, state, base_path / 'rgb')

    if not use_new_init:
        rgb_path = main_rgb_path
        depth_path = main_depth_path
        init_nodes = initialize(rgb_path, depth_path, state, base_path / 'rgb')

        w2c = extr.copy()  # 4×4
        init_nodes = (np.linalg.inv(w2c) @ np.concatenate([init_nodes, np.ones((init_nodes.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]

    state.init_nodes = init_nodes  # N×3

    # ------------------------------------------------------------------ #
    # FIRST PASS:  initialisation
    # ------------------------------------------------------------------ #
    # Build the actual tracker -------------------------------------------------
    p = state.params
    state.tracker = Tracker(
        state.init_nodes.shape[0],
        p["visibility_threshold"], p["beta"], p["lambda"],
        p["alpha"], p["k_vis"], p["mu"],
        p["max_iter"], p["tol"],
        p["beta_pre_proc"], p["lambda_pre_proc"],
        p["lle_weight"],
    )
    # Pre-compute geodesic coordinates of the initial nodes
    cum = np.cumsum(np.linalg.norm(np.diff(state.init_nodes, axis=0), axis=1))
    state.geodesic_node_coord = [0.0] + cum.tolist()

    state.tracker.initialize_nodes(state.init_nodes)
    state.tracker.initialize_geodesic_coord(state.geodesic_node_coord)

    state.Y = state.init_nodes.copy()

    # ------------------------------------------------------------
    # Frame-by-frame loop (anywhere in your code)
    # ------------------------------------------------------------

    if os.path.exists(save_base_path / 'pcds_vis_2d'):
        shutil.rmtree(save_base_path / 'pcds_vis_2d')
    os.makedirs(save_base_path / 'pcds_vis_2d', exist_ok=True)

    if os.path.exists(save_base_path / 'pcds'):
        shutil.rmtree(save_base_path / 'pcds')
    os.makedirs(save_base_path / 'pcds', exist_ok=True)

    if os.path.exists(save_base_path / 'results'):
        shutil.rmtree(save_base_path / 'results')
    os.makedirs(save_base_path / 'results', exist_ok=True)

    if os.path.exists(save_base_path / 'tracking'):
        shutil.rmtree(save_base_path / 'tracking')
    os.makedirs(save_base_path / 'tracking', exist_ok=True)

    cnt = 0
    skip_frames = 1
    for t in range(0, n_frames, skip_frames):
        pts_all = []
        colors_all = []
        pts_vis_all = []
        colors_vis_all = []

        for cam_id in range(n_cameras):
            if not (base_path / f'camera_{cam_id}' / 'rgb' / f'{t:06d}.jpg').exists():
                import ipdb; ipdb.set_trace()
            color = cv2.imread(str(base_path / f'camera_{cam_id}' / 'rgb' / f'{t:06d}.jpg'))  # H×W×3
            mask = cv2.imread(str(save_base_path / f'mask_cam_{cam_id}' / f'{t:06d}.png'), cv2.IMREAD_GRAYSCALE)
            depth = cv2.imread(str(base_path / f'camera_{cam_id}' / 'depth' / f'{t:06d}.png'), cv2.IMREAD_UNCHANGED) / 1000.0  # H×W
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)  # OpenCV BGR → RGB
            color = color.astype(np.float32) / 255.0  # convert to float32 [0, 1]
            color_orig = color.copy()  # (H, W, 3)

            pts = depth2fgpcd(
                depth,
                intrs[cam_id]
            )
            pts = pts.reshape(480, 848, 3)
            pts_orig = pts.copy()  # (H, W, 3)
            depth_mask = np.logical_and(depth > 0.0, depth < 1.5)
            depth_mask_orig = depth_mask.copy()

            # new: only keep points within the bbox
            bbox_mask = get_mask_raw(depth, intrs[cam_id], extrs[cam_id], state.bbox)
            depth_mask = np.logical_and(depth_mask, bbox_mask)

            depth_mask = np.logical_and(depth_mask, mask > 0)  # (H, W)

            if True:
                pts = pts[depth_mask]  # filter out invalid points
                pts = pts.reshape(-1, 3)

                color = color[depth_mask]
                color = color.reshape(-1, 3)  # (N, 3)

                w2c = extrs[cam_id]
                pts = (np.linalg.inv(w2c) @ np.concatenate([pts, np.ones((pts.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]  # (N, 3)
                pts = pts.reshape(-1, 3)
                pts_all.append(pts)
                colors_all.append(color)

            # if False:
            #     pts = pts_orig[depth_mask_orig]  # filter out invalid points
            #     pts = pts.reshape(-1, 3)

            #     color = color_orig[depth_mask_orig]
            #     color = color.reshape(-1, 3)  # (N, 3)

            #     w2c = extrs[cam_id]
            #     pts = (np.linalg.inv(w2c) @ np.concatenate([pts, np.ones((pts.shape[0], 1)).astype(np.float32)], axis=1).T).T[:, :3]  # (N, 3)
            #     pts = pts.reshape(-1, 3)
            #     pts_vis_all.append(pts)
            #     colors_vis_all.append(color)
        
        if True:
            pts_all = np.concatenate(pts_all, axis=0)
            colors_all = np.concatenate(colors_all, axis=0)

            # new: remove points near the gripper
            remove_points_near_gripper = True
            if remove_points_near_gripper:
                with open(base_path / 'robot' / f'{t:06d}.json', 'r') as f:
                        robot_data = json.load(f)

                fingertip_to_base = np.array(robot_data['obs.fingertip2base'])
                wrist_to_base = np.array(robot_data['obs.ee2base'])

                # lift the fingertip up a bit
                fingertip_to_base = fingertip_to_base.copy()
                actual_length = 0.155
                fingertip_to_base[:3, 3] = wrist_to_base[:3, 3] * (0.175 - actual_length) / 0.175 + fingertip_to_base[:3, 3] * actual_length / 0.175

                cam_to_base = np.array([
                    [-0.024842,  0.739324, -0.672891,  0.834982],
                    [ 0.999691,  0.017805, -0.017344,  0.048634],
                    [-0.000842, -0.673114, -0.739538,  0.476852],
                    [ 0.,        0.,        0.,        1.      ]
                ])  # cam2base
                base_to_cam = np.linalg.inv(cam_to_base)  # base2cam
                intrs, extrs = load_camera(base_path)
                board_to_cam = extrs[1]
                cam_to_board = np.linalg.inv(board_to_cam)
                base_to_board = cam_to_board @ base_to_cam
                fingertip_to_board = base_to_board @ fingertip_to_base

                fingertip = fingertip_to_board[:3, 3]

                pts_mask = np.linalg.norm(pts_all - fingertip, axis=1) > 0.025  # keep points further away from the fingertip
                pts_all = pts_all[pts_mask]
                colors_all = colors_all[pts_mask]

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts_all)
            pcd.colors = o3d.utility.Vector3dVector(colors_all)

            # pcd = pcd.voxel_down_sample(voxel_size=0.02)

            outliers = None
            new_outlier = None
            rm_iter = 0
            while new_outlier is None or len(new_outlier.points) > 0:
                _, inlier_idx = pcd.remove_statistical_outlier(
                    nb_neighbors = 200, std_ratio = 2.5 + rm_iter * 0.5
                )
                new_pcd = pcd.select_by_index(inlier_idx)
                new_outlier = pcd.select_by_index(inlier_idx, invert=True)
                if outliers is None:
                    outliers = new_outlier
                else:
                    outliers += new_outlier
                pcd = new_pcd
                rm_iter += 1

        # if False:
        #     pts_vis_all = np.concatenate(pts_vis_all, axis=0)
        #     colors_vis_all = np.concatenate(colors_vis_all, axis=0)
        #     pcd_vis = o3d.geometry.PointCloud()
        #     pcd_vis.points = o3d.utility.Vector3dVector(pts_vis_all)
        #     pcd_vis.colors = o3d.utility.Vector3dVector(colors_vis_all)
        #     o3d.io.write_point_cloud(f'pcds/pcd_full_{t:06d}.ply', pcd_vis)

        print(f'Frame {t}, number of points: {len(pcd.points)}')
        
        rgb = cv2.imread(str(base_path / f'camera_{main_camera_id}' / 'rgb' / f'{t:06d}.jpg'))  # H×W×3
        mask = cv2.imread(str(save_base_path / f'mask_cam_{main_camera_id}' / f'{t:06d}.png'), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(str(base_path / f'camera_{main_camera_id}' / 'depth' / f'{t:06d}.png'), cv2.IMREAD_UNCHANGED) / 1000.0  # H×W
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # OpenCV BGR → RGB

        # new: only keep points within 1.5m and within the bbox
        depth_mask = np.logical_and(depth > 0.0, depth < 1.5)
        bbox_mask = get_mask_raw(depth, state.proj_matrix[:3, :3], state.extr, state.bbox)
        depth_mask = np.logical_and(depth_mask, bbox_mask)

        mask = np.logical_and(mask > 0, depth_mask).astype(np.uint8) * 255

        # ------------------------------------------------------------------ #
        # Run the first tracking step
        # ------------------------------------------------------------------ #

        outputs, state = tracker_rollout(pcd, rgb, mask, depth, state, base_path, save_base_path, t)
        cv2.imwrite(f'{str(save_base_path)}/pcds_vis_2d/{cnt:06d}.jpg', outputs["tracking_img"])
        cnt += 1

        with open(f'{str(save_base_path)}/tracking/{t:06d}.pkl', 'wb') as f:
            pkl.dump(outputs['result_nodes'], f)

        camera_meta = get_camera_custom(center=(0, 0, -0.2), distance=1.0, azimuth=45.0, elevation=40)
        intr_vis = camera_meta['intr']
        extr_vis = camera_meta['w2c']
        

        do_vis = True

        if do_vis:
            with open(base_path / 'robot' / f'{t:06d}.json', 'r') as f:
                robot_data = json.load(f)

            fingertip_to_base = np.array(robot_data['obs.fingertip2base'])
            wrist_to_base = np.array(robot_data['obs.ee2base'])

            # lift the fingertip up a bit
            fingertip_to_base = fingertip_to_base.copy()
            actual_length = 0.155
            fingertip_to_base[:3, 3] = wrist_to_base[:3, 3] * (0.175 - actual_length) / 0.175 + fingertip_to_base[:3, 3] * actual_length / 0.175

            cam_to_base = np.array([
                [-0.024842,  0.739324, -0.672891,  0.834982],
                [ 0.999691,  0.017805, -0.017344,  0.048634],
                [-0.000842, -0.673114, -0.739538,  0.476852],
                [ 0.,        0.,        0.,        1.      ]
            ])  # cam2base
            base_to_cam = np.linalg.inv(cam_to_base)  # base2cam
            intrs, extrs = load_camera(base_path)
            board_to_cam = extrs[1]
            cam_to_board = np.linalg.inv(board_to_cam)
            base_to_board = cam_to_board @ base_to_cam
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

        if do_vis and t == 0:
            os.makedirs(save_base_path / 'pcds_vis_3d', exist_ok=True)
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
            # capture frame
            vis.capture_screen_image(f'{str(save_base_path)}/pcds_vis_3d/{t:06d}.jpg', do_render=True)

        elif do_vis:
            nodes = o3d.io.read_triangle_mesh(f'{str(save_base_path)}/pcds/nodes_{t:06d}.ply')
            pcd = o3d.io.read_point_cloud(f'{str(save_base_path)}/pcds/pcd_{t:06d}.ply')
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
            # capture frame
            vis.capture_screen_image(f'{str(save_base_path)}/pcds_vis_3d/{t:06d}.jpg', do_render=True)

    make_video(
        image_root=save_base_path / 'pcds_vis_2d',
        video_path=save_base_path / 'pcds_vis_2d.mp4',
        image_pattern='%06d.jpg',
        frame_rate=30
    )

    make_video(
        image_root=save_base_path / 'pcds_vis_3d',
        video_path=save_base_path / 'pcds_vis_3d.mp4',
        image_pattern='%06d.jpg',
        frame_rate=30
    )


if __name__ == "__main__":
    params = {
        # ── initialization parameters ────────────────────────────────────────────
        "num_of_nodes":      50,             # number of nodes to track

        # ── core GLTP / CPD parameters ───────────────────────────────────────────
        "beta":              0.45,           # MCT kernel width
        "lambda":            10000,          # MCT rigidity
        "alpha":             3.0,            # correspondence-prior weight
        "mu":                0.1,            # noise ratio
        "max_iter":          50,
        "tol":               0.0002,

        # ── visibility & occlusion handling ──────────────────────────────────────
        "k_vis":             50.0,
        "d_vis":             0.1,
        "visibility_threshold": 0.02,       # τ_vis (metres)

        # ── geometry / image specifics ───────────────────────────────────────────
        "dlo_pixel_width":   5,             # projected rope width (pixels)
        "downsample_leaf_size": 0.008,       # voxel-grid size (metres)

        # ── pre-processing GLTP (quick alignment) ───────────────────────────────
        "beta_pre_proc":     3.0,
        "lambda_pre_proc":   1.0,
        "lle_weight":        10.0,
    }
    main(params)