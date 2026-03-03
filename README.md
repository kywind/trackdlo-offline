# Rope tracking

Implementation of the [TrackDLO algorithm](https://github.com/RMDLO/trackdlo) in Python, packaged as `trackdlo`.

## Installation
```
uv venv --python 3.10
source .venv/bin/activate
pip install -e .
```

### Import
```python
from trackdlo import Tracker, TrackerState
```

## Data preparation
Download demo data from [here](https://drive.google.com/file/d/1iClYmGbCgOuUiRrixJ_2hCrMMcz7sv4h/view?usp=sharing) and unzip it into the `data/` dir.

Final codebase structure:
```
trackdlo-offline/
  - data/
    - 20250807_cable_sysid_v3_processed/
      - episode_0000/
      - episode_0001/
      - episode_0002/
  - result/
    (leave empty)
  - third-party/
    - GroundingDINO
    - sam2
  - trackdlo/       # pip-installable package
  - examples/       # runnable scripts
  - pyproject.toml
  - README.md
```


## Visualize dataset
Generate and save a demo video using the demo rgb images:
```
python examples/vis_nodes_with_robot.py data/20250807_cable_sysid_v3_processed/episode_0002
```
This will save videos to
```
data/20250807_cable_sysid_v3_processed/episode_xxxx_camera_x.mp4
```

## Launch tracking
Add `--do_segmentation` if the result dir is empty or does not have masks (if you are using the demo data and episode 0002, then the masks should be under `result/result-20250807_cable_sysid_v3_processed-episode_0002-debug/mask_cam_0`). If there's nothing there, you need to add this flag.

Add the path to the `base_to_board.json` (the robot base to calibration board/world frame transformation; the world frame is defined by the camera's extrinsics. For the demo data, the extrinsics and intrinsics are saved under `data/20250807_cable_sysid_v3_processed/episode_xxxx/calibration`). It should come with your latest calibration. If you do not have the path yet, here is the corresponding one with the demo dataset:
```json
{
    "base_to_board": [
        [-0.018317515574589445, -0.9997415224885045, -0.013469827952393777,  0.16910341622191924],
        [-0.9998198058226203,    0.01838347542730905, -0.004792700736690745,  0.5493032346774639],
        [ 0.005039123047789905,  0.013379618355765099, -0.9998979919736692,  -0.0003878487355917226],
        [ 0.0,                   0.0,                   0.0,                   1.0]
    ]
}
```
To run the sample code below, you need to save it to `data/base_to_board.json`.

A sample command to run if you have the codebase structure mentioned above:
```
python examples/run.py \
  data/20250807_cable_sysid_v3_processed/episode_0002 \
  result/result-20250807_cable_sysid_v3_processed-episode_0002 \
  --base_to_board_path data/base_to_board.json \
  --text_prompts 'white cable.' \
  --do_segmentation
```

Or if you have other datasets:
```
python examples/run.py \
  dataset/<dataset_name>/episode_xxxx \
  result/<dataset_name>-episodexxxx \
  --base_to_board_path /path/to/base_to_board.json \
  --text_prompts 'white cable.' \
  --do_segmentation
```

## Visualize results
Once `examples/run.py` successfully finishes, there should be lots of subdirs created under the result dir:
```
result/
  - result-20250807_cable_sysid_v3_processed-episode_0002/
    - init_mask/       # segmentation mask, main camera, frame 0
    - mask_cam_0/      # segmentation mask, camera 0
    - mask_cam_1/      # segmentation mask, camera 1
    - mask_cam_2/      # segmentation mask, camera 2
    - mask_vis_cam_0/  # visualization of segmentation, camera 0
    - mask_vis_cam_1/  # visualization of segmentation, camera 1
    - mask_vis_cam_2/  # visualization of segmentation, camera 2
    - pcds/            # object pcd
    - pcds_vis_2d/ (and .mp4)  # nodes overlay on images
    - pcds_vis_3d/ (and .mp4)  # nodes overlay on object pcd
    - results/         # tracking results: nodes, object pcds, robot gripper finger locations, ...
    - tracking/        # nodes in 3D
```

Now to visualize the results in 3D:
```
python examples/vis_nodes_with_robot.py \
  data/20250807_cable_sysid_v3_processed/episode_0002 \
  result/result-20250807_cable_sysid_v3_processed-episode_0002 \
  --base_to_board_path data/base_to_board.json
```
This will also create `pcds_vis_3d_with_robot` (and `.mp4`) under the result dir.
