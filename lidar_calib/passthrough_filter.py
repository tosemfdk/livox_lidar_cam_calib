import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


def read_pcd(path):
    path = Path(path)
    pcd = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pcd.points)
    if xyz.size == 0:
        raise ValueError(f"Open3D loaded no points from: {path}")
    return xyz.astype(np.float32, copy=False), pcd


def write_xyz_binary_pcd(path, xyz):
    path = Path(path)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    ok = o3d.io.write_point_cloud(str(path), pcd, write_ascii=False, compressed=False)
    if not ok:
        raise RuntimeError(f"Open3D failed to write PCD: {path}")


def filter_xyz(xyz, x_range, y_range, z_range):
    finite = np.isfinite(xyz).all(axis=1)
    mask = (
        finite
        & (xyz[:, 0] >= x_range[0])
        & (xyz[:, 0] <= x_range[1])
        & (xyz[:, 1] >= y_range[0])
        & (xyz[:, 1] <= y_range[1])
        & (xyz[:, 2] >= z_range[0])
        & (xyz[:, 2] <= z_range[1])
    )
    return xyz[mask], mask


def axis_stats(xyz):
    if len(xyz) == 0:
        return None
    return {
        "min": xyz.min(axis=0).astype(float).tolist(),
        "max": xyz.max(axis=0).astype(float).tolist(),
        "mean": xyz.mean(axis=0).astype(float).tolist(),
    }


def sample_points(xyz, max_points, seed=7):
    if len(xyz) <= max_points:
        return xyz
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(xyz), size=max_points, replace=False)
    return xyz[indices]


def set_equal_axis(ax, x_values, y_values, margin=0.05):
    x_min, x_max = float(np.min(x_values)), float(np.max(x_values))
    y_min, y_max = float(np.min(y_values)), float(np.max(y_values))
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    span = max(x_span, y_span)
    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    half = 0.5 * span * (1.0 + margin)
    ax.set_xlim(x_mid - half, x_mid + half)
    ax.set_ylim(y_mid - half, y_mid + half)
    ax.set_aspect("equal", adjustable="box")


def plot_projection(path, original, filtered, axes, axis_labels, title, limits=None):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ox, oy = original[:, axes[0]], original[:, axes[1]]
    fx, fy = filtered[:, axes[0]], filtered[:, axes[1]]

    ax.scatter(ox, oy, s=0.12, c="#b8b8b8", alpha=0.22, linewidths=0, label="all sampled")
    if len(filtered) > 0:
        ax.scatter(fx, fy, s=0.25, c="#ff2f92", alpha=0.75, linewidths=0, label="passthrough")

    if limits is not None:
        xmin, xmax, ymin, ymax = limits
        ax.plot(
            [xmin, xmax, xmax, xmin, xmin],
            [ymin, ymin, ymax, ymax, ymin],
            color="#222222",
            linewidth=1.0,
            label="filter range",
        )

    ax.set_title(title)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", markerscale=8)

    if len(filtered) > 0:
        merged_x = np.concatenate([ox, fx])
        merged_y = np.concatenate([oy, fy])
    else:
        merged_x, merged_y = ox, oy
    set_equal_axis(ax, merged_x, merged_y)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(args):
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "passthrough_debug"
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = dataset_dir / args.input_name
    xyz, _ = read_pcd(input_path)

    x_range = (args.x_min, args.x_max)
    y_range = (args.y_min, args.y_max)
    z_range = (args.z_min, args.z_max)
    filtered, mask = filter_xyz(xyz, x_range, y_range, z_range)

    filtered_path = output_dir / "passthrough_cloud.pcd"
    write_xyz_binary_pcd(filtered_path, filtered)

    original_sample = sample_points(xyz, args.max_plot_points)
    filtered_sample = sample_points(filtered, args.max_plot_points)
    plot_projection(
        output_dir / "01_xy_top_view.png",
        original_sample,
        filtered_sample,
        axes=(0, 1),
        axis_labels=("x [m]", "y [m]"),
        title="Passthrough filter - XY top view",
        limits=(x_range[0], x_range[1], y_range[0], y_range[1]),
    )
    plot_projection(
        output_dir / "02_xz_side_view.png",
        original_sample,
        filtered_sample,
        axes=(0, 2),
        axis_labels=("x [m]", "z [m]"),
        title="Passthrough filter - XZ side view",
        limits=(x_range[0], x_range[1], z_range[0], z_range[1]),
    )
    plot_projection(
        output_dir / "03_yz_front_view.png",
        original_sample,
        filtered_sample,
        axes=(1, 2),
        axis_labels=("y [m]", "z [m]"),
        title="Passthrough filter - YZ front view",
        limits=(y_range[0], y_range[1], z_range[0], z_range[1]),
    )

    summary = {
        "dataset_dir": str(dataset_dir),
        "input_pcd": str(input_path),
        "output_pcd": str(filtered_path),
        "pcd_backend": {
            "library": "open3d",
            "version": o3d.__version__,
        },
        "filter": {
            "x_range_m": list(x_range),
            "y_range_m": list(y_range),
            "z_range_m": list(z_range),
        },
        "counts": {
            "input_points": int(len(xyz)),
            "filtered_points": int(len(filtered)),
            "removed_points": int(len(xyz) - len(filtered)),
            "kept_ratio": float(len(filtered) / len(xyz)) if len(xyz) else 0.0,
            "finite_input_points": int(np.isfinite(xyz).all(axis=1).sum()),
        },
        "input_xyz_stats": axis_stats(xyz),
        "filtered_xyz_stats": axis_stats(filtered),
        "output_files": [
            "passthrough_cloud.pcd",
            "01_xy_top_view.png",
            "02_xz_side_view.png",
            "03_yz_front_view.png",
            "summary.json",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"wrote: {output_dir}")
    print(f"input_points: {len(xyz)}")
    print(f"filtered_points: {len(filtered)}")
    print(f"kept_ratio: {summary['counts']['kept_ratio']:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Apply an XYZ passthrough filter to a binary PCD file")
    parser.add_argument("--dataset-dir", default="lidar_calib/lidar_calib_1")
    parser.add_argument("--input-name", default="accumulated_cloud.pcd")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=3.0)
    parser.add_argument("--y-min", type=float, default=-1.0)
    parser.add_argument("--y-max", type=float, default=1.0)
    parser.add_argument("--z-min", type=float, default=-2.0)
    parser.add_argument("--z-max", type=float, default=2.0)
    parser.add_argument("--max-plot-points", type=int, default=250000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
