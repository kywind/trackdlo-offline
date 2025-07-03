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

from utils import extract_connected_skeleton
from trackdlo_tracker import Tracker
from trackdlo_state import TrackerState
from segmentation import SegmentationModel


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

    assert state.segmentation_model is not None
    masks, objects, input_boxes = state.segmentation_model.segment(image, depth=depth, intr=state.proj_matrix[:3, :3], extr=state.extr, bbox=state.bbox, text_prompts=state.text_prompts)
    mask = masks[0, 0].astype(np.uint8) * 255  # (H, W)

    # save mask
    os.makedirs('mask', exist_ok=True)
    cv2.imwrite('mask/000000.png', mask)
    # import ipdb; ipdb.set_trace()
    
    rgb_paths = sorted(glob.glob(str(video_path / '*.jpg')))
    state.segmentation_model.segment_video(mask, objects, input_boxes, video_path, rgb_paths)

    make_video(Path('mask_vis'), Path('mask_vis.mp4'), image_pattern='%06d.jpg', frame_rate=150)

    mask = cv2.cvtColor(mask.copy(), cv2.COLOR_GRAY2BGR)

    # returns the pixel coord of points (in order). a list of lists
    img_scale = 1
    extracted_chains = extract_connected_skeleton(visualize_process=False, mask=mask, img_scale=img_scale, seg_length=8, max_curvature=25)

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



def tracker_rollout(rgb: np.ndarray,
                    mask: np.ndarray,
                    depth: np.ndarray,
                    state: TrackerState) -> Dict[str, Any]:
    """
    Port of the huge C++ `Callback`.  Returns a dict collecting everything the
    ROS version *published* so callers can decide what to do (log, save,
    visualise, …).

    * rgb  - uint8 HxWx3,  BGR like OpenCV
    * depth - uint16 HxW,  millimetres
    * state - persistent object (modified in-place!)
    """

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
    pc = build_point_cloud(mask, depth, rgb, state.proj_matrix)
    pc_down = voxel_down_sample(pc, state.downsample_leaf)
    X = np.asarray(pc_down.points)                     # (M, 3) float64

    # -- 3.  Visibility tests ----------------------------------------
    Y = state.Y                                       # (N, 3)
    if Y.size == 0 or X.size == 0:
        return {"tracking_img": rgb}                  # nothing to track

    # KD-Trees are far faster than the O(N×M) loops in C++
    kd_x = scipy.spatial.cKDTree(X)
    kd_y = scipy.spatial.cKDTree(Y)

    # shortest distance from every node→point and point→node
    d_node2pt, idx_node = kd_x.query(Y)               # (N,), (N,)
    d_pt2node, idx_pt = kd_y.query(X)                 # (M,), (M,)

    visible_nodes = np.where(d_node2pt <= state.visibility_threshold)[0]
    visible_nodes = visible_nodes.tolist()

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
    state.tracker.tracking_step(X, visible_nodes,
                                visible_ext,
                                rgb.shape[0], rgb.shape[1])
    state.Y = state.tracker.get_tracking_result()
    guide_nodes = state.tracker.get_guide_nodes()
    priors = state.tracker.get_correspondence_pairs()
    # state.algo_total += (time.perf_counter() - t0_algo) * 1000.0

    # -- 5.  Visualisation (tracking overlay) -------------------------
    proj = state.proj_matrix
    ones = np.ones((state.Y.shape[0], 1))
    nodes_h = np.hstack([state.Y, ones])              # N×4
    img_coords = (proj @ nodes_h.T).T                 # N×3

    img_coords_xy = (img_coords[:, :2] / img_coords[:, 2:3]).astype(int)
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


    vis = False
    if vis:
        import pyvista as pv
        width = 640
        height = 640
        plotter = pv.Plotter(lighting='three lights', off_screen=True, window_size=(width, height))  # type: ignore
        plotter.set_background('white')
        center = [0, 0, 0]
        distance = 3.0
        azimuth = 0.0
        elevation = 30.0
        plotter.camera_position = get_camera_custom(center, distance, azimuth, elevation)
        plotter.enable_shadows()

        plotter.add_mesh(polydata, style='points', name=blob, render_points_as_spheres=True, 
            point_size=radius * cfg.render.radius_scale, color=list(blob_cfg.bsdf_pcd.reflectance.value))
        plotter.add_mesh(polydata_target, style='points', name=f'{blob}_target', render_points_as_spheres=True, 
            point_size=radius * cfg.render.radius_scale, color='green')
        for j in range(n_eef):
            gripper = pv.Sphere(center=grippers[j, :3], radius=grippers[j, -2])
            plotter.add_mesh(gripper, color='blue', name=f'{blob}_gripper_{j}')
        if use_gripper_points:
            assert gripper_points_seq is not None
            gripper_points = gripper_points_seq[i].cpu().detach().numpy()
            gripper_points = (gripper_points - 0.5) * scale + 0.5
            gripper_points = np.clip(gripper_points, radius, 1 - radius)
            gripper_polydata = pv.PolyData(gripper_points)
            plotter.add_mesh(gripper_polydata, style='points', name=f'{blob}_gripper_points', render_points_as_spheres=True, point_size=radius * cfg.render.radius_scale, color='blue')

        plotter.show(auto_close=False, screenshot=str(self.exp_root / 'pv' / f'{pv_id:04d}' / f'{i:04d}.png'))  # f'{i // cfg.render.skip_frame:04d}.png'))



    return results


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



if __name__=='__main__':

    # ------------------------------------------------------------
    # Startup (once)
    # ------------------------------------------------------------

    params = {
        # ── initialization parameters ────────────────────────────────────────────
        "num_of_nodes":      30,             # number of nodes to track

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
        "visibility_threshold": 0.008,       # τ_vis (metres)

        # ── geometry / image specifics ───────────────────────────────────────────
        "dlo_pixel_width":   10,             # projected rope width (pixels)
        "downsample_leaf_size": 0.008,       # voxel-grid size (metres)

        # ── pre-processing GLTP (quick alignment) ───────────────────────────────
        "beta_pre_proc":     3.0,
        "lambda_pre_proc":   1.0,
        "lle_weight":        10.0,
    }

    state = TrackerState(params)

    state.text_prompts = 'black thick cable.'  # text prompts for segmentation

    base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/cable_pickup_processed/episode_0000/camera_1')
    # base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/test/1749160894/camera_0')
    # base_path = Path('/home/zhangkaifeng/projects/trackdlo-offline/1749677422/camera_0')

    rgb_path = base_path / 'rgb' / '000000.jpg'
    depth_path = base_path / 'depth' / '000000.png'

    n_frames = len(list((base_path / 'rgb').glob('*.jpg')))
    print(f'Number of frames: {n_frames}')

    intrs, extrs = load_camera(Path('./test'))
    intr = intrs[0]
    extr = extrs[0]
    bbox = np.array([
        [-2, 2],  # x min, x max
        [-2, 2],  # y min, y max
        [-2, 2]   # z min, z max
    ]).astype(float)
    seg_model = SegmentationModel()

    # register perception model
    state.segmentation_model = seg_model
    state.extr = extr
    state.bbox = bbox
    state.proj_matrix = np.concatenate([intr, np.zeros((3, 1))], axis=1)  # 3×3

    init_nodes = initialize(rgb_path, depth_path, state, base_path / 'rgb')
    state.init_nodes = init_nodes  # N×3

    # ------------------------------------------------------------
    # Frame-by-frame loop (anywhere in your code)
    # ------------------------------------------------------------
    cnt = 0
    for t in range(0, n_frames, 15):
        rgb = cv2.imread(str(base_path / 'rgb' / f'{t:06d}.jpg'))  # H×W×3
        mask = cv2.imread(str(Path('mask') / f'{t:06d}.png'), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(str(base_path / 'depth' / f'{t:06d}.png'), cv2.IMREAD_UNCHANGED) / 1000.0  # H×W
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # OpenCV BGR → RGB

        outputs = tracker_rollout(rgb, mask, depth, state)

        cv2.imwrite(f'test_output/{cnt:06d}.jpg', outputs["tracking_img"])
        cnt += 1

    make_video(
        image_root=Path('test_output'),
        video_path=Path('test_output.mp4'),
        image_pattern='%06d.jpg',
        frame_rate=10
    )
