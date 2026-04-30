# livox_lidar_cam_calib

Core LiDAR-camera calibration pipeline for Livox point clouds and RealSense
checkerboard images.

This repository intentionally keeps raw captures and generated debug artifacts
out of git. Commit the pipeline code and lightweight configuration only; keep
capture folders such as `lidar_calib/lidar_calib_1/` local.

## Tracked Core

- `lidar_calib/lidar_calib.py` - optional ROS 2 capture node for synced camera image and accumulated LiDAR PCD
- `lidar_calib/process_board_image.py` - checkerboard pose, camera plane, and outer-border line feature extraction
- `lidar_calib/segment_lidar_planes.py` - LiDAR ROI, two-plane segmentation, board-band filtering, and boundary line extraction
- `lidar_calib/estimate_extrinsic.py` - single-pose LiDAR-to-camera extrinsic optimization
- `lidar_calib/estimate_joint_extrinsic.py` - multi-pose rigid extrinsic refinement
- `lidar_calib/estimate_joint_similarity.py` - optional 7-DoF similarity diagnostic/refinement
- `lidar_calib/colorize_lidar_points.py` - RGB projection check using an estimated extrinsic
- `lidar_calib/realsense_intrinsic.yml` - example RealSense intrinsic calibration file

## Data Layout

Each local capture dataset is expected to contain:

```text
lidar_calib/lidar_calib_N/
  accumulated_cloud.pcd
  calibration_image.png
```

These folders are ignored by `.gitignore`, along with `*.pcd`, ROS bag formats,
and generated debug/visualization output directories.

## Setup

```bash
uv sync
```

The `pyproject.toml`, `uv.lock`, and `.python-version` files are committed so
the Python environment can be recreated with uv. The offline calibration scripts
use the Python dependencies in `pyproject.toml`. The ROS 2 capture node
additionally requires ROS packages such as `rclpy`, `sensor_msgs`, and
`cv_bridge` from your ROS environment.

## Pipeline

Capture a dataset, if needed:

```bash
python lidar_calib/lidar_calib.py --output_dir lidar_calib/lidar_calib_1
```

For each calibration pose, extract camera and LiDAR features:

```bash
uv run python lidar_calib/process_board_image.py \
  --dataset-dir lidar_calib/lidar_calib_1 \
  --intrinsic lidar_calib/realsense_intrinsic.yml

uv run python lidar_calib/segment_lidar_planes.py \
  --dataset-dir lidar_calib/lidar_calib_1 \
  --band-mode sigma \
  --sigma-multiplier 3 \
  --output-dir lidar_calib/lidar_calib_1/plane_filter_debug_sigma3
```

Estimate a single-pose extrinsic:

```bash
uv run python lidar_calib/estimate_extrinsic.py \
  --dataset-dir lidar_calib/lidar_calib_1 \
  --lidar-debug-dir lidar_calib/lidar_calib_1/plane_filter_debug_sigma3
```

After repeating the feature extraction and single-pose estimate for multiple
poses, run the joint rigid optimization:

```bash
uv run python lidar_calib/estimate_joint_extrinsic.py \
  --dataset-dirs \
    lidar_calib/lidar_calib_1 \
    lidar_calib/lidar_calib_3 \
    lidar_calib/lidar_calib_6 \
    lidar_calib/lidar_calib_9
```

Optional RGB projection validation:

```bash
uv run python lidar_calib/colorize_lidar_points.py \
  --dataset-dir lidar_calib/lidar_calib_2 \
  --extrinsic-result lidar_calib/joint_extrinsic_debug_1_3_6_9/joint_extrinsic_result.json
```

The default checkerboard configuration is 7 by 10 squares, 0.10 m square size,
and 0.075 m outer white border. Override the corresponding CLI flags if your
target differs.
