import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def load_intrinsics(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f"Could not open intrinsic file: {path}")

    camera = fs.getNode("camera_0")
    camera_matrix = camera.getNode("camera_matrix").mat()
    distortion = camera.getNode("distortion_vector").mat()
    width = int(camera.getNode("img_width").real())
    height = int(camera.getNode("img_height").real())
    fs.release()

    if camera_matrix is None or distortion is None:
        raise ValueError(f"Invalid OpenCV intrinsic YAML: {path}")

    return camera_matrix, distortion.reshape(-1, 1), (width, height)


def load_undistorted_image_and_matrix(dataset_dir, args, output_dir):
    image_debug_dir = Path(args.image_debug_dir) if args.image_debug_dir else dataset_dir / "image_processing_debug"
    summary_path = image_debug_dir / "summary.json"
    undistorted_path = image_debug_dir / "01_undistorted.png"

    if summary_path.exists() and undistorted_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        image = cv2.imread(str(undistorted_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read: {undistorted_path}")
        return image, np.asarray(summary["camera_matrix_undistorted"], dtype=np.float64), {
            "source": "existing_image_processing_debug",
            "image": str(undistorted_path),
            "camera_matrix": "summary.camera_matrix_undistorted",
        }

    image_path = dataset_dir / args.image_name
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read: {image_path}")

    camera_matrix, distortion, intrinsic_size = load_intrinsics(Path(args.intrinsic))
    h, w = image.shape[:2]
    if intrinsic_size != (w, h):
        raise ValueError(f"Intrinsic size {intrinsic_size} does not match image size {(w, h)}")

    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        distortion,
        (w, h),
        args.undistort_alpha,
        (w, h),
    )
    undistorted = cv2.undistort(image, camera_matrix, distortion, None, new_camera_matrix)
    generated_path = output_dir / "00_undistorted_source_image.png"
    cv2.imwrite(str(generated_path), undistorted)
    return undistorted, new_camera_matrix, {
        "source": "generated_from_intrinsic_yaml",
        "image": str(generated_path),
        "camera_matrix": "cv2.getOptimalNewCameraMatrix result",
    }


def read_xyz(path):
    pcd = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pcd.points, dtype=np.float64)
    if xyz.size == 0:
        raise RuntimeError(f"Open3D loaded no points from: {path}")
    return xyz


def sample_points(xyz, max_points, seed):
    if max_points <= 0 or len(xyz) <= max_points:
        return xyz
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(xyz), size=max_points, replace=False))
    return xyz[indices]


def transform_points(r, t, xyz):
    return (r @ xyz.T).T + t.reshape(1, 3)


def project_points(points_camera, camera_matrix):
    z = points_camera[:, 2]
    valid = z > 1e-6
    uv = np.full((len(points_camera), 2), np.nan, dtype=np.float64)
    uv[valid] = (points_camera[valid, :2] / z[valid, None]) @ camera_matrix[:2, :2].T + camera_matrix[:2, 2]
    return uv, valid


def write_colored_pcd(path, xyz, rgb):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0))
    o3d.io.write_point_cloud(str(path), pcd, write_ascii=False, compressed=True)


def load_extrinsic(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    extrinsic = data["extrinsic_camera_from_lidar"]
    return np.asarray(extrinsic["R"], dtype=np.float64), np.asarray(extrinsic["t_m"], dtype=np.float64), data


def run(args):
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "rgb_colorized_joint"
    output_dir.mkdir(parents=True, exist_ok=True)

    r, t, extrinsic_data = load_extrinsic(args.extrinsic_result)
    image, camera_matrix, image_source = load_undistorted_image_and_matrix(dataset_dir, args, output_dir)
    points_lidar = read_xyz(dataset_dir / args.input_name)
    points_lidar = sample_points(points_lidar, args.max_points, args.sample_seed)

    points_camera = transform_points(r, t, points_lidar)
    uv, z_valid = project_points(points_camera, camera_matrix)
    finite = z_valid & np.isfinite(uv).all(axis=1)
    pixel_xy = np.zeros((len(uv), 2), dtype=np.int64)
    pixel_xy[finite] = np.round(uv[finite]).astype(np.int64)

    h, w = image.shape[:2]
    in_image = (
        finite
        & (pixel_xy[:, 0] >= 0)
        & (pixel_xy[:, 0] < w)
        & (pixel_xy[:, 1] >= 0)
        & (pixel_xy[:, 1] < h)
    )

    valid_pixel_xy = pixel_xy[in_image]
    rgb = image[valid_pixel_xy[:, 1], valid_pixel_xy[:, 0]].astype(np.float64)[:, ::-1] / 255.0
    valid_lidar = points_lidar[in_image]
    valid_camera = points_camera[in_image]

    lidar_pcd = output_dir / "01_rgb_colored_lidar_points_lidar_frame.pcd"
    camera_pcd = output_dir / "02_rgb_colored_lidar_points_camera_frame.pcd"
    write_colored_pcd(lidar_pcd, valid_lidar, rgb)
    write_colored_pcd(camera_pcd, valid_camera, rgb)

    overlay = image.copy()
    overlay_uv = uv[in_image]
    overlay_rgb = rgb
    if args.max_overlay_points > 0 and len(overlay_uv) > args.max_overlay_points:
        rng = np.random.default_rng(args.sample_seed + 99)
        indices = np.sort(rng.choice(len(overlay_uv), size=args.max_overlay_points, replace=False))
        overlay_uv = overlay_uv[indices]
        overlay_rgb = overlay_rgb[indices]
    for (x, y), color_rgb in zip(np.round(overlay_uv).astype(np.int32), overlay_rgb):
        if 0 <= x < w and 0 <= y < h:
            color_bgr = tuple(int(round(value * 255.0)) for value in color_rgb[::-1])
            cv2.circle(overlay, (int(x), int(y)), 1, color_bgr, -1, cv2.LINE_AA)
    cv2.putText(
        overlay,
        "RGB-colored LiDAR projection using supplied extrinsic",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    overlay_path = output_dir / "03_rgb_colored_lidar_projection_on_image.png"
    cv2.imwrite(str(overlay_path), overlay)

    summary = {
        "dataset_dir": str(dataset_dir),
        "input_pcd": str(dataset_dir / args.input_name),
        "extrinsic_result": str(args.extrinsic_result),
        "extrinsic_source_datasets": extrinsic_data.get("datasets"),
        "convention": "X_camera = R_camera_lidar @ X_lidar + t_camera_lidar",
        "R_camera_lidar": r.astype(float).tolist(),
        "t_camera_lidar_m": t.astype(float).tolist(),
        "image_source": image_source,
        "input_points": int(len(points_lidar)),
        "valid_colored_points": int(len(valid_lidar)),
        "valid_ratio": float(len(valid_lidar) / len(points_lidar)) if len(points_lidar) else 0.0,
        "output_files": [
            lidar_pcd.name,
            camera_pcd.name,
            overlay_path.name,
            "summary.json",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"wrote: {output_dir}")
    print(f"input_points: {len(points_lidar)}")
    print(f"valid_colored_points: {len(valid_lidar)}")
    print(f"valid_ratio: {summary['valid_ratio']:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Colorize LiDAR PCD by sampling image RGB with a supplied LiDAR-to-camera extrinsic")
    parser.add_argument("--dataset-dir", default="lidar_calib/lidar_calib_2")
    parser.add_argument("--input-name", default="accumulated_cloud.pcd")
    parser.add_argument("--image-name", default="calibration_image.png")
    parser.add_argument("--intrinsic", default="lidar_calib/realsense_intrinsic.yml")
    parser.add_argument("--image-debug-dir", default=None)
    parser.add_argument("--extrinsic-result", default="lidar_calib/joint_extrinsic_debug_1_3_6_9/joint_extrinsic_result.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--undistort-alpha", type=float, default=0.0)
    parser.add_argument("--max-points", type=int, default=0)
    parser.add_argument("--max-overlay-points", type=int, default=50000)
    parser.add_argument("--sample-seed", type=int, default=23)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
