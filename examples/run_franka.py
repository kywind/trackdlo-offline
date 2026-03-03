"""Run TrackDLO on sim2real Franka recordings.

World frame = robot base frame.
Intrinsics and extrinsics (base_to_cam) are read from cfg/real_world.yaml.
Only the two fixed cameras are used; the wrist camera is ignored.

Usage:
    cd trackdlo-offline
    python examples/run_franka.py \\
        /path/to/recording/episode_XXXX \\
        /path/to/result/dir \\
        [--cfg /path/to/sim2real/cfg/real_world.yaml] \\
        [--main_camera_serial 239222303404] \\
        [--text_prompts 'blue rope.'] [--do_segmentation]
"""

from pathlib import Path
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image
import open3d as o3d
import scipy.spatial
import scipy.spatial.transform
import scipy.interpolate
import glob
import shutil
import pickle as pkl
import json
import yaml
import argparse

from trackdlo.utils import extract_connected_skeleton
from trackdlo.trackdlo_tracker import Tracker
from trackdlo.trackdlo_state import TrackerState
from trackdlo.segmentation import SegmentationModel, depth2fgpcd, get_mask_raw
from vis_video import make_video


# ---------------------------------------------------------------------------
# Calibration loading from real_world.yaml
# ---------------------------------------------------------------------------

def load_cfg(cfg_path: Path):
    """Load intrinsics and base_to_cam extrinsics from real_world.yaml.

    Returns
    -------
    intrinsics : dict[serial -> np.ndarray (3, 3)]
    extrinsics : dict[serial -> np.ndarray (4, 4)]  base_to_cam
    """
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    intrinsics = {
        str(k): np.array(v, dtype=np.float32)
        for k, v in cfg.get("intrinsics", {}).items()
    }
    extrinsics = {
        str(k): np.array(v, dtype=np.float32)
        for k, v in cfg.get("extrinsics", {}).items()
    }
    return intrinsics, extrinsics


# ---------------------------------------------------------------------------
# Robot state helpers  (world = base, so no extra transform needed)
# ---------------------------------------------------------------------------

def ee_to_matrix(ee_pos, ee_quat_xyzw) -> np.ndarray:
    """Convert EE pos + quaternion [x,y,z,w] -> 4x4 homogeneous matrix (EE-to-base)."""
    R = scipy.spatial.transform.Rotation.from_quat(ee_quat_xyzw).as_matrix()
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = ee_pos
    return T


def get_gripper_tip_in_base(robot_data: dict, gripper_length: float) -> np.ndarray:
    """Return fingertip position in base (= world) frame."""
    ee_pos  = np.array(robot_data['obs.ee_pos'],  dtype=np.float32)
    ee_quat = np.array(robot_data['obs.ee_quat'], dtype=np.float32)  # [x,y,z,w]
    ee2base = ee_to_matrix(ee_pos, ee_quat)

    tip_in_ee      = np.array([0.0, 0.0, gripper_length, 1.0], dtype=np.float32)
    fingertip_base = (ee2base @ tip_in_ee)[:3]
    wrist_base     = ee2base[:3, 3]

    # interpolate between wrist and fingertip (matches original run.py logic)
    nominal = 0.175
    return wrist_base * (nominal - gripper_length) / nominal + fingertip_base * gripper_length / nominal


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def initialize(rgb_path, depth_path, state, visualize_process=False):
    image = Image.open(rgb_path)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) / 1000.0
    depth_mask = np.logical_and(depth > 0.0, depth < 1.5)
    bbox_mask  = get_mask_raw(depth, state.proj_matrix[:3, :3], state.extr, state.bbox)
    depth_mask = np.logical_and(depth_mask, bbox_mask)

    if visualize_process:
        # Normalize to [0, 1] for visualization
        depth_clipped = depth.copy()
        depth_clipped[depth_clipped > 1.5] = 1.5
        depth_normalized = (depth_clipped - np.min(depth_clipped)) / (np.max(depth_clipped) - np.min(depth_clipped) + 1e-8)

        depth_vis = (depth_normalized * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
        cv2.imshow("Depth", depth_colored)
        while True:
            key = cv2.waitKey(10)
            if key == 27:  # escape
                cv2.destroyAllWindows()
                break

    assert state.segmentation_model is not None
    masks, objects, input_boxes = state.segmentation_model.segment(
        image, depth=depth,
        intr=state.proj_matrix[:3, :3], extr=state.extr,
        bbox=state.bbox, text_prompts=state.text_prompts,
    )
    mask = masks[0, 0].astype(np.uint8) * 255
    mask = cv2.cvtColor(mask.copy(), cv2.COLOR_GRAY2BGR)
    mask = np.logical_and(mask > 0, depth_mask[:, :, None]).astype(np.uint8) * 255

    # dilate and erode to close holes (especially important for thin objects like cables)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=2)

    if visualize_process:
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

    extracted_chains = extract_connected_skeleton(
        visualize_process=visualize_process,
        mask=mask, img_scale=1, seg_length=8, max_curvature=25,
    )
    all_pixel_coords = []
    for chain in extracted_chains:
        all_pixel_coords += chain
    print('Finished extracting chains.')

    all_pixel_coords = np.flip(np.array(all_pixel_coords), 1)
    pc_z = depth[tuple(map(tuple, all_pixel_coords.T))]
    f, cx, cy = state.proj_matrix[0, 0], state.proj_matrix[0, 2], state.proj_matrix[1, 2]
    pc_x = (all_pixel_coords[:, 1] - cx) * pc_z / f
    pc_y = (all_pixel_coords[:, 0] - cy) * pc_z / f
    pts3d = np.vstack((pc_x, pc_y, pc_z)).T
    pts3d = pts3d[~((pts3d[:, 0] == 0) & (pts3d[:, 1] == 0) & (pts3d[:, 2] == 0))]
    print('Number of points after filtering:', len(pts3d))

    tck, _ = scipy.interpolate.splprep(pts3d.T, s=0.001)

    # 1st pass: coarse sample to estimate arc length
    spline_pts = np.vstack(scipy.interpolate.splev(np.linspace(0, 1, 300), tck)).T

    # 2nd pass: resample at 1 mm resolution for accurate arc-length parameterisation
    num_true_pts = int(np.sum(np.linalg.norm(np.diff(spline_pts, axis=0), axis=1)) * 1000)
    spline_pts = np.vstack(scipy.interpolate.splev(np.linspace(0, 1, num_true_pts), tck)).T

    # Subsample evenly to num_of_nodes
    idx = np.linspace(0, num_true_pts - 1, state.num_of_nodes).astype(int)
    init_nodes = spline_pts[idx]
    print('Number of nodes:', len(init_nodes))
    return init_nodes.astype(np.float32)


# ---------------------------------------------------------------------------
# Per-frame tracker rollout
# ---------------------------------------------------------------------------

def tracker_rollout(pc: o3d.geometry.PointCloud,
                    rgb: np.ndarray,
                    mask: np.ndarray,
                    state: TrackerState,
                    base_path: Path,
                    save_base_path: Path,
                    frame_id: int,
                    gripper_length: float,
                    remove_points_near_gripper: bool) -> Dict[str, Any]:

    pc_down = pc.voxel_down_sample(voxel_size=state.downsample_leaf)
    X = np.asarray(pc_down.points)
    Y = state.Y
    if Y.size == 0 or X.size == 0:
        return None, state

    kd_x = scipy.spatial.cKDTree(X)
    d_node2pt, _ = kd_x.query(Y)

    visible_nodes: List[int] = np.where(d_node2pt <= state.visibility_threshold)[0].tolist()
    visible_ext: List[int] = []
    for i in range(len(visible_nodes) - 1):
        visible_ext.append(visible_nodes[i])
        if abs(state.geodesic_node_coord[visible_nodes[i + 1]] -
               state.geodesic_node_coord[visible_nodes[i]]) <= state.d_vis:
            visible_ext.extend(range(visible_nodes[i] + 1, visible_nodes[i + 1]))
    if visible_nodes:
        visible_ext.append(visible_nodes[-1])

    state.tracker.tracking_step(X, visible_nodes, visible_ext)
    state.Y     = state.tracker.get_tracking_result()
    guide_nodes = state.tracker.get_guide_nodes()
    priors      = state.tracker.get_correspondence_pairs()

    # 2-D overlay
    proj      = state.proj_matrix
    nodes_h   = np.hstack([state.Y, np.ones((state.Y.shape[0], 1))])
    nodes_cam = (state.w2c @ nodes_h.T).T
    ic        = (proj @ nodes_cam.T).T
    img_xy    = (ic[:, :2] / ic[:, 2:3]).astype(int)

    rgb_vis      = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    tracking_img = (0.5 * rgb_vis + 0.5 * cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)).astype(np.uint8)
    idx_sorted   = np.argsort(np.linalg.norm(state.Y[:-1] + state.Y[1:], axis=1))[::-1]
    for i in idx_sorted:
        p1, p2  = tuple(img_xy[i]), tuple(img_xy[i + 1])
        v, v1   = i in visible_nodes, (i + 1) in visible_nodes
        cv2.line(tracking_img,   p1, p2, (0, 255, 0) if v  else (0, 0, 255), 5)
        cv2.circle(tracking_img, p1, 7,  (0, 150, 255) if v  else (0, 0, 255), -1)
        cv2.circle(tracking_img, p2, 7,  (0, 150, 255) if v1 else (0, 0, 255), -1)

    # Save 3-D assets
    spheres = None
    for i in range(state.Y.shape[0]):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=0.005)
        s.translate(state.Y[i])
        s.paint_uniform_color([1, 0, 0])
        spheres = s if spheres is None else spheres + s
    o3d.io.write_triangle_mesh(f'{save_base_path}/pcds/nodes_{frame_id:06d}.ply', spheres)
    o3d.io.write_point_cloud(f'{save_base_path}/pcds/pcd_{frame_id:06d}.ply', pc_down)

    # Robot fingertip (in base = world frame)
    fingertip = None
    robot_f = base_path / 'robot' / f'{frame_id:06d}.json'
    if remove_points_near_gripper and robot_f.exists():
        with open(robot_f) as f:
            robot_data = json.load(f)
        try:
            fingertip = get_gripper_tip_in_base(robot_data, gripper_length)
        except KeyError:
            pass

    res = {
        'nodes':              state.Y,
        'point_cloud':        np.asarray(pc_down.points),
        'point_cloud_colors': np.asarray(pc_down.colors),
        'visible_nodes':      visible_nodes,
    }
    if fingertip is not None:
        res['robot_fingertip'] = fingertip
    np.savez_compressed(f'{save_base_path}/results/{frame_id:06d}.npz', **res)

    return {"tracking_img": tracking_img, "filtered_pc": pc_down,
            "result_nodes": state.Y, "guide_nodes": guide_nodes,
            "corr_priors": priors, "visible_nodes": visible_nodes}, state


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base_path",      type=Path, help="Episode dir (.../episode_XXXX)")
    ap.add_argument("save_base_path", type=Path, help="Output dir for results")
    ap.add_argument("--cfg", type=Path,
                    default=Path(__file__).parents[3] / "cfg" / "real_world.yaml",
                    help="Path to real_world.yaml (default: auto-detected from repo root)")
    ap.add_argument("--main_camera_serial", type=str, default=None,
                    help="Serial of the main camera for init and 2-D overlay. "
                         "Defaults to the last fixed camera listed in real_world.yaml.")
    ap.add_argument("--text_prompts", type=str, default="white cable.")
    ap.add_argument("--bbox", type=float, nargs=6, default=[-0.1, 0.8, -0.5, 0.5, 0.0, 0.6],
                    help="Workspace bbox in base frame: xmin xmax ymin ymax zmin zmax")
    ap.add_argument("--gripper_length", type=float, default=0.155)
    ap.add_argument("--do_segmentation", action="store_true")
    ap.add_argument("--remove_points_near_gripper", action="store_true", default=True)
    ap.add_argument("--visualize_init_process", action="store_true")
    args = ap.parse_args()

    base_path: Path = args.base_path
    save_base_path: Path = args.save_base_path
    save_base_path.mkdir(parents=True, exist_ok=True)

    # ── Load calibration ─────────────────────────────────────────────────────
    intrinsics, extrinsics = load_cfg(args.cfg)

    metadata       = json.loads((base_path / "metadata.json").read_text())
    serial_numbers = metadata["serial_numbers"]  # ordered list: cam0, cam1, cam2, ...

    # Only use cameras whose serials appear in real_world.yaml extrinsics
    fixed_cam_dirs = [(i, s) for i, s in enumerate(serial_numbers) if s in extrinsics]
    if not fixed_cam_dirs:
        raise ValueError(
            f"No fixed cameras found. Recording serials: {serial_numbers}, "
            f"calibrated serials: {list(extrinsics.keys())}"
        )

    # Choose main camera
    if args.main_camera_serial:
        main_serial  = args.main_camera_serial
        main_cam_dir = next(i for i, s in fixed_cam_dirs if s == main_serial)
    else:
        main_cam_dir, main_serial = fixed_cam_dirs[-1]  # last fixed cam by default

    intr = intrinsics[main_serial]
    extr = extrinsics[main_serial]  # base_to_cam

    print(f"Fixed cameras : {[(d, s) for d, s in fixed_cam_dirs]}")
    print(f"Main camera   : camera_{main_cam_dir}  (serial {main_serial})")

    # ── TrackDLO params ──────────────────────────────────────────────────────
    params = {
        "num_of_nodes":         10,
        "beta":                 0.45,
        "lambda":               10000,
        "alpha":                3.0,
        "mu":                   0.1,
        "max_iter":             50,
        "tol":                  0.0002,
        "k_vis":                50.0,
        "d_vis":                0.1,
        "visibility_threshold": 0.02,
        "dlo_pixel_width":      20,
        "downsample_leaf_size": 0.008,
        "beta_pre_proc":        3.0,
        "lambda_pre_proc":      1.0,
        "lle_weight":           10.0,
    }
    state = TrackerState(params)
    state.text_prompts        = args.text_prompts
    state.segmentation_model  = SegmentationModel(
        sam2_checkpoint=str(Path(__file__).parents[2] / "sam2/checkpoints/sam2.1_hiera_large.pt"))
    state.extr                = extr
    state.bbox                = np.array(args.bbox, dtype=float).reshape(3, 2)
    state.proj_matrix         = np.concatenate([intr, np.zeros((3, 1))], axis=1)  # 3×4
    state.w2c                 = extr.copy()

    main_rgb_path   = base_path / f"camera_{main_cam_dir}" / "rgb"   / "000000.jpg"
    main_depth_path = base_path / f"camera_{main_cam_dir}" / "depth" / "000000.png"
    n_frames = len(list((base_path / f"camera_{main_cam_dir}" / "rgb").glob("*.jpg")))
    print(f"Frames: {n_frames},  text prompts: {state.text_prompts}")

    # ── Segmentation ─────────────────────────────────────────────────────────
    if args.do_segmentation:
        for cam_dir, serial in fixed_cam_dirs:
            rgb_path   = base_path / f"camera_{cam_dir}" / "rgb"   / "000000.jpg"
            depth_path = base_path / f"camera_{cam_dir}" / "depth" / "000000.png"
            image = Image.open(rgb_path)
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) / 1000.0

            masks, objects, input_boxes = state.segmentation_model.segment(
                image, depth=depth,
                intr=state.proj_matrix[:3, :3], extr=state.extr,
                bbox=state.bbox, text_prompts=state.text_prompts,
            )
            mask = masks[0, 0].astype(np.uint8) * 255
            (save_base_path / "init_mask").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_base_path / "init_mask" / f"cam_{cam_dir}.png"), mask)

            video_path        = base_path / f"camera_{cam_dir}" / "rgb"
            rgb_paths         = sorted(glob.glob(str(video_path / "*.jpg")))
            save_dir_mask     = save_base_path / f"mask_cam_{cam_dir}"
            save_dir_mask_vis = save_base_path / f"mask_vis_cam_{cam_dir}"
            if save_dir_mask.exists():     shutil.rmtree(save_dir_mask)
            if save_dir_mask_vis.exists(): shutil.rmtree(save_dir_mask_vis)
            save_dir_mask.mkdir(parents=True)
            save_dir_mask_vis.mkdir(parents=True)
            state.segmentation_model.segment_video(
                mask, objects, input_boxes,
                video_path, rgb_paths, save_dir_mask, save_dir_mask_vis,
            )

    # ── Initialise tracker ───────────────────────────────────────────────────
    init_nodes = initialize(main_rgb_path, main_depth_path, state,
                            visualize_process=args.visualize_init_process)
    # camera space -> base (world) space
    cam_to_base = np.linalg.inv(extr)
    init_nodes  = (cam_to_base @
                   np.hstack([init_nodes,
                               np.ones((init_nodes.shape[0], 1), dtype=np.float32)]).T).T[:, :3]
    state.init_nodes = init_nodes

    p = state.params
    state.tracker = Tracker(
        state.init_nodes.shape[0],
        p["visibility_threshold"], p["beta"], p["lambda"],
        p["alpha"], p["k_vis"], p["mu"],
        p["max_iter"], p["tol"],
        p["beta_pre_proc"], p["lambda_pre_proc"], p["lle_weight"],
    )
    cum = np.cumsum(np.linalg.norm(np.diff(state.init_nodes, axis=0), axis=1))
    state.geodesic_node_coord = [0.0] + cum.tolist()
    state.tracker.initialize_nodes(state.init_nodes)
    state.tracker.initialize_geodesic_coord(state.geodesic_node_coord)
    state.Y = state.init_nodes.copy()

    for d in ["pcds_vis_2d", "pcds", "results", "tracking"]:
        p_ = save_base_path / d
        if p_.exists(): shutil.rmtree(p_)
        p_.mkdir(parents=True)

    # ── Frame loop ───────────────────────────────────────────────────────────
    cnt = 0
    for t in range(n_frames):
        pts_all, colors_all = [], []

        for cam_dir, serial in fixed_cam_dirs:
            rgb_f   = base_path / f"camera_{cam_dir}" / "rgb"   / f"{t:06d}.jpg"
            depth_f = base_path / f"camera_{cam_dir}" / "depth" / f"{t:06d}.png"
            mask_f  = save_base_path / f"mask_cam_{cam_dir}" / f"{t:06d}.png"
            if not rgb_f.exists() or not mask_f.exists():
                continue

            color     = cv2.imread(str(rgb_f))
            mask      = cv2.imread(str(mask_f), cv2.IMREAD_GRAYSCALE)
            depth     = cv2.imread(str(depth_f), cv2.IMREAD_UNCHANGED) / 1000.0
            color_rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            cam_intr  = intrinsics[serial]
            cam_extr  = extrinsics[serial]  # base_to_cam

            depth_mask = np.logical_and(depth > 0.0, depth < 1.5)
            bbox_mask  = get_mask_raw(depth, cam_intr, cam_extr, state.bbox)
            depth_mask = np.logical_and(np.logical_and(depth_mask, bbox_mask), mask > 0)

            pts      = depth2fgpcd(depth, cam_intr).reshape(depth.shape[0], depth.shape[1], 3)
            pts_filt = pts[depth_mask]
            col_filt = color_rgb[depth_mask]

            cam_to_base_i = np.linalg.inv(cam_extr)
            pts_base = (cam_to_base_i @
                        np.hstack([pts_filt,
                                   np.ones((pts_filt.shape[0], 1), dtype=np.float32)]).T).T[:, :3]
            pts_all.append(pts_base)
            colors_all.append(col_filt)

        if not pts_all:
            print(f"Frame {t}: no valid point cloud, skipping")
            continue

        pts_all    = np.concatenate(pts_all,    axis=0)
        colors_all = np.concatenate(colors_all, axis=0)

        # Gripper proximity filter (all in base frame)
        if args.remove_points_near_gripper:
            robot_f = base_path / "robot" / f"{t:06d}.json"
            if robot_f.exists():
                with open(robot_f) as f:
                    robot_data = json.load(f)
                try:
                    fingertip  = get_gripper_tip_in_base(robot_data, args.gripper_length)
                    keep       = np.linalg.norm(pts_all - fingertip, axis=1) > 0.025
                    pts_all    = pts_all[keep]
                    colors_all = colors_all[keep]
                except KeyError:
                    pass

        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts_all)
        pc.colors = o3d.utility.Vector3dVector(colors_all)

        main_rgb_t  = cv2.imread(str(base_path / f"camera_{main_cam_dir}" / "rgb"   / f"{t:06d}.jpg"))
        main_mask_t = cv2.imread(str(save_base_path / f"mask_cam_{main_cam_dir}" / f"{t:06d}.png"),
                                  cv2.IMREAD_GRAYSCALE)
        if main_rgb_t is None or main_mask_t is None:
            continue

        result, state = tracker_rollout(
            pc, main_rgb_t, main_mask_t,
            state, base_path, save_base_path, t,
            args.gripper_length, args.remove_points_near_gripper,
        )
        if result is None:
            continue

        cv2.imwrite(str(save_base_path / "pcds_vis_2d" / f"{cnt:06d}.jpg"),
                    result["tracking_img"])
        with open(save_base_path / "tracking" / f"{cnt:06d}.pkl", "wb") as f:
            pkl.dump(result["result_nodes"], f)

        cnt += 1
        if cnt % 10 == 0:
            print(f"Processed {cnt}/{n_frames} frames")

    make_video(
        image_root=save_base_path / "pcds_vis_2d",
        video_path=save_base_path / "pcds_vis_2d.mp4",
        image_pattern="%06d.jpg",
        frame_rate=30
    )
    print(f"Done. Results saved to {save_base_path}")


if __name__ == "__main__":
    save_base_path = Path("/home/zhangkaifeng/projects/sim2real/log/results-trackdlo/20260227-195703-episode_0003")
    make_video(
        image_root=save_base_path / "pcds_vis_2d",
        video_path=save_base_path / "pcds_vis_2d.mp4",
        image_pattern="%06d.jpg",
        frame_rate=30
    )
    print(f"Done. Results saved to {save_base_path}")
