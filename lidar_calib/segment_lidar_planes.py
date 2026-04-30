import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from passthrough_filter import axis_stats, filter_xyz, sample_points, write_xyz_binary_pcd


VIEW_SPECS = [
    ((0, 1), ("x [m]", "y [m]"), "XY top"),
    ((0, 2), ("x [m]", "z [m]"), "XZ side"),
    ((1, 2), ("y [m]", "z [m]"), "YZ front"),
]


def read_xyz(path):
    pcd = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pcd.points)
    if xyz.size == 0:
        raise ValueError(f"Open3D loaded no points from: {path}")
    return xyz.astype(np.float32, copy=False)


def make_pcd(xyz):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    return pcd


def normalize_plane(plane):
    normal = np.asarray(plane[:3], dtype=np.float64)
    norm = np.linalg.norm(normal)
    if norm < 1e-12:
        raise ValueError(f"Invalid plane normal: {plane}")
    normal /= norm
    d = float(plane[3]) / norm

    # Keep signs deterministic for summaries.
    largest_axis = int(np.argmax(np.abs(normal)))
    if normal[largest_axis] < 0:
        normal = -normal
        d = -d
    return normal, d


def point_plane_signed_distance(xyz, normal, d):
    return xyz @ normal + d


def segment_two_planes(xyz, distance_threshold, ransac_n, num_iterations):
    remaining = make_pcd(xyz)
    remaining_indices = np.arange(len(xyz), dtype=np.int64)
    planes = []

    for plane_index in range(2):
        if len(remaining.points) < ransac_n:
            raise RuntimeError("Not enough points left to segment two planes")
        model, local_inliers = remaining.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=ransac_n,
            num_iterations=num_iterations,
        )
        if len(local_inliers) == 0:
            raise RuntimeError(f"RANSAC found no inliers for plane {plane_index + 1}")

        local_inliers = np.asarray(local_inliers, dtype=np.int64)
        roi_inliers = remaining_indices[local_inliers]
        normal, d = normalize_plane(model)
        planes.append(
            {
                "name": f"plane_{plane_index + 1}",
                "normal": normal,
                "d": d,
                "inlier_indices": roi_inliers,
            }
        )

        keep_mask = np.ones(len(remaining_indices), dtype=bool)
        keep_mask[local_inliers] = False
        remaining_indices = remaining_indices[keep_mask]
        remaining = remaining.select_by_index(local_inliers.tolist(), invert=True)

    return planes, remaining_indices


def plane_metrics(name, xyz, normal, d, inlier_indices):
    inliers = xyz[inlier_indices]
    origin_dist = np.linalg.norm(inliers, axis=1)
    signed_dist = point_plane_signed_distance(inliers, normal, d)
    return {
        "name": name,
        "normal_unit": normal.astype(float).tolist(),
        "d_m": float(d),
        "equation": "normal_unit dot X_lidar + d_m = 0",
        "inlier_count": int(len(inlier_indices)),
        "inlier_ratio_of_roi": float(len(inlier_indices) / len(xyz)) if len(xyz) else 0.0,
        "origin_distance_m": {
            "min": float(np.min(origin_dist)),
            "median": float(np.median(origin_dist)),
            "p95": float(np.percentile(origin_dist, 95)),
            "max": float(np.max(origin_dist)),
        },
        "signed_distance_abs_m": {
            "mean": float(np.mean(np.abs(signed_dist))),
            "median": float(np.median(np.abs(signed_dist))),
            "max": float(np.max(np.abs(signed_dist))),
        },
        "xyz_stats": axis_stats(inliers),
    }


def choose_floor_plane(plane_summaries):
    return max(plane_summaries, key=lambda item: item["origin_distance_m"]["p95"])


def layer_sample(layer, max_points, seed):
    sampled = dict(layer)
    sampled["points"] = sample_points(layer["points"], max_points, seed=seed)
    return sampled


def view_limits(layers, axes, margin=0.05):
    points = [layer["points"][:, axes] for layer in layers if len(layer["points"]) > 0]
    if not points:
        return (-1.0, 1.0), (-1.0, 1.0)
    merged = np.vstack(points)
    mins = merged.min(axis=0).astype(float)
    maxs = merged.max(axis=0).astype(float)
    spans = np.maximum(maxs - mins, 1e-6)
    centers = 0.5 * (mins + maxs)
    half = 0.5 * np.max(spans) * (1.0 + margin)
    return (centers[0] - half, centers[0] + half), (centers[1] - half, centers[1] + half)


def draw_range_box(ax, axes, x_range, y_range, z_range):
    ranges = [x_range, y_range, z_range]
    first = ranges[axes[0]]
    second = ranges[axes[1]]
    ax.plot(
        [first[0], first[1], first[1], first[0], first[0]],
        [second[0], second[0], second[1], second[1], second[0]],
        color="#202020",
        linewidth=0.9,
        label="coarse ROI",
    )


def plot_three_views(path, layers, title, x_range=None, y_range=None, z_range=None):
    sampled_layers = [layer_sample(layer, layer.get("max_points", 160000), i + 17) for i, layer in enumerate(layers)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    fig.suptitle(title, fontsize=13)

    for ax, (axis_pair, labels, view_title) in zip(axes, VIEW_SPECS):
        for layer in sampled_layers:
            points = layer["points"]
            if len(points) == 0:
                continue
            ax.scatter(
                points[:, axis_pair[0]],
                points[:, axis_pair[1]],
                s=layer.get("size", 0.25),
                c=layer["color"],
                alpha=layer.get("alpha", 0.65),
                linewidths=0,
                label=layer["label"],
            )

        if x_range is not None and y_range is not None and z_range is not None:
            draw_range_box(ax, axis_pair, x_range, y_range, z_range)

        xlim, ylim = view_limits(sampled_layers, axis_pair)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(view_title)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.grid(True, linewidth=0.35, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=min(5, len(by_label)))
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def plot_distance_histogram(path, distances, band_m):
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.hist(distances, bins=160, color="#707070", alpha=0.8)
    ax.axvline(-band_m, color="#ff2f92", linewidth=1.5, label=f"-{band_m:.2f}m")
    ax.axvline(band_m, color="#ff2f92", linewidth=1.5, label=f"+{band_m:.2f}m")
    ax.axvline(0.0, color="#202020", linewidth=1.0, label="board plane")
    ax.set_title("Signed distance to selected board plane")
    ax.set_xlabel("signed distance [m]")
    ax.set_ylabel("point count")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plane_basis(normal, d):
    normal = np.asarray(normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    reference = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(reference, normal))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    basis_u = np.cross(reference, normal)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(normal, basis_u)
    basis_v /= np.linalg.norm(basis_v)
    origin = -float(d) * normal
    return origin, basis_u, basis_v


def project_to_plane_2d(xyz, origin, basis_u, basis_v):
    centered = np.asarray(xyz, dtype=np.float64) - origin
    return np.column_stack([centered @ basis_u, centered @ basis_v])


def unproject_from_plane_2d(points_2d, origin, basis_u, basis_v):
    points_2d = np.asarray(points_2d, dtype=np.float64)
    return origin + np.outer(points_2d[:, 0], basis_u) + np.outer(points_2d[:, 1], basis_v)


def voxel_downsample_xyz(xyz, voxel_size_m):
    if voxel_size_m <= 0:
        return np.asarray(xyz, dtype=np.float32)
    pcd = make_pcd(xyz)
    downsampled = pcd.voxel_down_sample(voxel_size_m)
    return np.asarray(downsampled.points, dtype=np.float32)


def angular_gap_edge_mask(points_2d, radius_m, threshold_deg, min_neighbors):
    if len(points_2d) == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)

    points_3d = np.column_stack([points_2d, np.zeros(len(points_2d), dtype=np.float64)])
    pcd = make_pcd(points_3d)
    tree = o3d.geometry.KDTreeFlann(pcd)
    threshold_rad = np.deg2rad(threshold_deg)

    edge_mask = np.zeros(len(points_2d), dtype=bool)
    max_gaps = np.zeros(len(points_2d), dtype=np.float64)
    neighbor_counts = np.zeros(len(points_2d), dtype=np.int32)

    for i, point in enumerate(points_3d):
        _, neighbor_indices, _ = tree.search_radius_vector_3d(point, radius_m)
        neighbor_indices = [idx for idx in neighbor_indices if idx != i]
        neighbor_counts[i] = len(neighbor_indices)
        if len(neighbor_indices) < min_neighbors:
            continue

        deltas = points_2d[neighbor_indices] - points_2d[i]
        nonzero = np.linalg.norm(deltas, axis=1) > 1e-9
        deltas = deltas[nonzero]
        if len(deltas) < min_neighbors:
            continue

        angles = np.sort(np.arctan2(deltas[:, 1], deltas[:, 0]))
        gaps = np.diff(angles)
        wrap_gap = (angles[0] + 2.0 * np.pi) - angles[-1]
        max_gap = max(float(np.max(gaps)) if len(gaps) else 0.0, float(wrap_gap))
        max_gaps[i] = max_gap
        edge_mask[i] = max_gap >= threshold_rad

    return edge_mask, np.rad2deg(max_gaps), neighbor_counts


def fit_line_tls(points_2d):
    centroid = np.mean(points_2d, axis=0)
    centered = points_2d - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    direction = direction / np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    c = -float(normal @ centroid)
    signed_distance = points_2d @ normal + c
    if np.median(signed_distance) < 0:
        normal = -normal
        c = -c
    return centroid, direction, normal, c


def line_distances(points_2d, normal, c):
    return np.abs(points_2d @ normal + c)


def ransac_fit_lines_2d(points_2d, max_lines, distance_threshold_m, min_inliers, iterations, seed):
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(points_2d), dtype=np.int64)
    lines = []

    for line_index in range(max_lines):
        if len(remaining) < min_inliers:
            break

        remaining_points = points_2d[remaining]
        best_local_inliers = None
        best_count = 0
        for _ in range(iterations):
            pair = rng.choice(len(remaining_points), size=2, replace=False)
            p0, p1 = remaining_points[pair[0]], remaining_points[pair[1]]
            delta = p1 - p0
            norm = np.linalg.norm(delta)
            if norm < 1e-9:
                continue

            direction = delta / norm
            normal = np.array([-direction[1], direction[0]], dtype=np.float64)
            c = -float(normal @ p0)
            distances = line_distances(remaining_points, normal, c)
            local_inliers = np.flatnonzero(distances <= distance_threshold_m)
            if len(local_inliers) > best_count:
                best_count = len(local_inliers)
                best_local_inliers = local_inliers

        if best_local_inliers is None or best_count < min_inliers:
            break

        inlier_points = remaining_points[best_local_inliers]
        centroid, direction, normal, c = fit_line_tls(inlier_points)
        refined_local_inliers = np.flatnonzero(line_distances(remaining_points, normal, c) <= distance_threshold_m)
        if len(refined_local_inliers) < min_inliers:
            refined_local_inliers = best_local_inliers
            inlier_points = remaining_points[refined_local_inliers]
            centroid, direction, normal, c = fit_line_tls(inlier_points)
        else:
            inlier_points = remaining_points[refined_local_inliers]

        projections = (inlier_points - centroid) @ direction
        t_min = float(np.min(projections))
        t_max = float(np.max(projections))
        endpoints_2d = np.vstack([centroid + t_min * direction, centroid + t_max * direction])
        global_inliers = remaining[refined_local_inliers]
        lines.append(
            {
                "name": f"edge_line_{line_index + 1}",
                "inlier_indices": global_inliers,
                "centroid_2d": centroid,
                "direction_2d": direction,
                "normal_2d": normal,
                "c_2d": c,
                "endpoints_2d": endpoints_2d,
                "inlier_count": int(len(global_inliers)),
                "length_m": float(np.linalg.norm(endpoints_2d[1] - endpoints_2d[0])),
            }
        )

        remove_mask = np.ones(len(remaining), dtype=bool)
        remove_mask[refined_local_inliers] = False
        remaining = remaining[remove_mask]

    return lines, remaining


def plot_plane_edge_detection_2d(path, points_2d, edge_2d, title):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    if len(points_2d) > 0:
        ax.scatter(points_2d[:, 0], points_2d[:, 1], s=0.3, c="#bdbdbd", alpha=0.25, linewidths=0, label="board plane points")
    if len(edge_2d) > 0:
        ax.scatter(edge_2d[:, 0], edge_2d[:, 1], s=0.65, c="#ff2f92", alpha=0.85, linewidths=0, label="angular gap edge")
    ax.set_title(title)
    ax.set_xlabel("plane u [m]")
    ax.set_ylabel("plane v [m]")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", markerscale=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lidar_edge_lines_2d(path, points_2d, edge_2d, lines, remaining_indices, title):
    colors = ["#ff3b30", "#147df5", "#34c759", "#ff9500", "#af52de", "#00c7be"]
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    if len(points_2d) > 0:
        ax.scatter(points_2d[:, 0], points_2d[:, 1], s=0.2, c="#d0d0d0", alpha=0.22, linewidths=0, label="board plane points")
    if len(remaining_indices) > 0:
        rem = edge_2d[remaining_indices]
        ax.scatter(rem[:, 0], rem[:, 1], s=0.5, c="#8e8e93", alpha=0.6, linewidths=0, label="unused edge candidates")

    for i, line in enumerate(lines):
        color = colors[i % len(colors)]
        inliers = edge_2d[line["inlier_indices"]]
        endpoints = line["endpoints_2d"]
        ax.scatter(inliers[:, 0], inliers[:, 1], s=0.7, c=color, alpha=0.8, linewidths=0, label=line["name"])
        ax.plot(endpoints[:, 0], endpoints[:, 1], color=color, linewidth=1.4)

    ax.set_title(title)
    ax.set_xlabel("plane u [m]")
    ax.set_ylabel("plane v [m]")
    ax.grid(True, linewidth=0.35, alpha=0.35)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", markerscale=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_lidar_edge_lines_3d_views(path, board_xyz, edge_xyz, line_segments_3d, title, max_points):
    colors = ["#ff3b30", "#147df5", "#34c759", "#ff9500", "#af52de", "#00c7be"]
    layers = [
        layer_sample({"label": "board normal band", "points": board_xyz, "color": "#bdbdbd", "alpha": 0.22, "size": 0.12, "max_points": max_points}, max_points, 31),
        layer_sample({"label": "angular gap edge", "points": edge_xyz, "color": "#ff2f92", "alpha": 0.8, "size": 0.25, "max_points": max_points}, max_points, 37),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    fig.suptitle(title, fontsize=13)

    for ax, (axis_pair, labels, view_title) in zip(axes, VIEW_SPECS):
        for layer in layers:
            points = layer["points"]
            if len(points) == 0:
                continue
            ax.scatter(
                points[:, axis_pair[0]],
                points[:, axis_pair[1]],
                s=layer.get("size", 0.25),
                c=layer["color"],
                alpha=layer.get("alpha", 0.65),
                linewidths=0,
                label=layer["label"],
            )
        for i, segment in enumerate(line_segments_3d):
            color = colors[i % len(colors)]
            ax.plot(
                segment[:, axis_pair[0]],
                segment[:, axis_pair[1]],
                color=color,
                linewidth=1.8,
                label=f"edge line {i + 1}",
            )

        xlim, ylim = view_limits(layers + [{"points": np.vstack(line_segments_3d) if line_segments_3d else np.empty((0, 3))}], axis_pair)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(view_title)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.grid(True, linewidth=0.35, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=min(6, len(by_label)))
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def robust_signed_distance_stats(distances):
    distances = np.asarray(distances, dtype=np.float64)
    if len(distances) == 0:
        return {
            "mean_m": None,
            "std_m": None,
            "median_m": None,
            "mad_m": None,
            "robust_sigma_m": None,
            "p95_abs_m": None,
            "p99_abs_m": None,
        }

    median = float(np.median(distances))
    abs_deviation = np.abs(distances - median)
    mad = float(np.median(abs_deviation))
    robust_sigma = float(1.4826 * mad)
    return {
        "mean_m": float(np.mean(distances)),
        "std_m": float(np.std(distances)),
        "median_m": median,
        "mad_m": mad,
        "robust_sigma_m": robust_sigma,
        "p95_abs_m": float(np.percentile(np.abs(distances), 95)),
        "p99_abs_m": float(np.percentile(np.abs(distances), 99)),
    }


def resolve_board_band_m(args, distances):
    stats = robust_signed_distance_stats(distances)
    if args.band_mode == "fixed":
        band_m = args.board_normal_band_m
    elif args.band_mode == "sigma":
        sigma = stats["robust_sigma_m"]
        if sigma is None or sigma <= 0:
            sigma = stats["std_m"]
        if sigma is None or sigma <= 0:
            raise RuntimeError("Could not derive a positive signed-distance sigma")
        band_m = args.sigma_multiplier * sigma
        if args.min_board_normal_band_m is not None:
            band_m = max(band_m, args.min_board_normal_band_m)
        if args.max_board_normal_band_m is not None:
            band_m = min(band_m, args.max_board_normal_band_m)
    else:
        raise ValueError(f"Unsupported band mode: {args.band_mode}")

    return float(band_m), stats


def run(args):
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "plane_filter_debug"
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = dataset_dir / args.input_name
    raw_xyz = read_xyz(input_path)

    x_range = (args.x_min, args.x_max)
    y_range = (args.y_min, args.y_max)
    z_range = (args.z_min, args.z_max)
    roi_xyz, roi_mask = filter_xyz(raw_xyz, x_range, y_range, z_range)
    roi_before_origin_filter = roi_xyz
    origin_distances = np.linalg.norm(roi_xyz, axis=1)
    roi_xyz = roi_xyz[origin_distances > args.min_origin_distance_m]
    if len(roi_xyz) == 0:
        raise RuntimeError("Coarse ROI and origin-distance filters removed all points")

    planes, residual_indices = segment_two_planes(
        roi_xyz,
        distance_threshold=args.ransac_distance_threshold,
        ransac_n=args.ransac_n,
        num_iterations=args.ransac_iterations,
    )
    plane_summaries = [
        plane_metrics(item["name"], roi_xyz, item["normal"], item["d"], item["inlier_indices"])
        for item in planes
    ]

    floor_summary = choose_floor_plane(plane_summaries)
    board_summary = next(item for item in plane_summaries if item["name"] != floor_summary["name"])
    floor_plane = next(item for item in planes if item["name"] == floor_summary["name"])
    board_plane = next(item for item in planes if item["name"] == board_summary["name"])

    floor_mask = np.zeros(len(roi_xyz), dtype=bool)
    floor_mask[floor_plane["inlier_indices"]] = True
    floor_removed_xyz = roi_xyz[~floor_mask]

    board_distances = point_plane_signed_distance(
        floor_removed_xyz,
        board_plane["normal"],
        board_plane["d"],
    )
    board_band_m, board_distance_stats = resolve_board_band_m(args, board_distances)
    board_band_mask = np.abs(board_distances) <= board_band_m
    board_band_xyz = floor_removed_xyz[board_band_mask]

    basis_origin, basis_u, basis_v = plane_basis(board_plane["normal"], board_plane["d"])
    edge_source_xyz = voxel_downsample_xyz(board_band_xyz, args.edge_voxel_size_m)
    edge_source_2d = project_to_plane_2d(edge_source_xyz, basis_origin, basis_u, basis_v)
    edge_mask, angular_gaps_deg, angular_neighbor_counts = angular_gap_edge_mask(
        edge_source_2d,
        radius_m=args.angular_gap_radius_m,
        threshold_deg=args.angular_gap_threshold_deg,
        min_neighbors=args.angular_gap_min_neighbors,
    )
    edge_xyz = edge_source_xyz[edge_mask]
    edge_2d = edge_source_2d[edge_mask]
    edge_gaps_deg = angular_gaps_deg[edge_mask]
    edge_neighbor_counts = angular_neighbor_counts[edge_mask]
    edge_lines, unused_edge_indices = ransac_fit_lines_2d(
        edge_2d,
        max_lines=args.edge_line_count,
        distance_threshold_m=args.edge_line_distance_threshold_m,
        min_inliers=args.edge_line_min_inliers,
        iterations=args.edge_line_ransac_iterations,
        seed=args.edge_line_ransac_seed,
    )
    line_segments_3d = [
        unproject_from_plane_2d(line["endpoints_2d"], basis_origin, basis_u, basis_v)
        for line in edge_lines
    ]

    write_xyz_binary_pcd(output_dir / "00_coarse_roi_cloud.pcd", roi_xyz)
    write_xyz_binary_pcd(output_dir / "01_plane_1_inliers.pcd", roi_xyz[planes[0]["inlier_indices"]])
    write_xyz_binary_pcd(output_dir / "02_plane_2_inliers.pcd", roi_xyz[planes[1]["inlier_indices"]])
    write_xyz_binary_pcd(output_dir / "03_floor_removed_cloud.pcd", floor_removed_xyz)
    write_xyz_binary_pcd(output_dir / "04_board_normal_band_cloud.pcd", board_band_xyz)
    write_xyz_binary_pcd(output_dir / "05_edge_source_downsampled_cloud.pcd", edge_source_xyz)
    write_xyz_binary_pcd(output_dir / "06_angular_gap_edge_cloud.pcd", edge_xyz)
    for i, line in enumerate(edge_lines, start=1):
        write_xyz_binary_pcd(output_dir / f"07_edge_line_{i}_inliers.pcd", edge_xyz[line["inlier_indices"]])

    plot_three_views(
        output_dir / "01_coarse_roi_views.png",
        [
            {"label": "raw sampled", "points": raw_xyz, "color": "#bdbdbd", "alpha": 0.18, "size": 0.08, "max_points": args.max_plot_points},
            {"label": "coarse ROI", "points": roi_xyz, "color": "#ff2f92", "alpha": 0.7, "size": 0.18, "max_points": args.max_plot_points},
        ],
        "Initial coarse XYZ passthrough",
        x_range=x_range,
        y_range=y_range,
        z_range=z_range,
    )
    plot_three_views(
        output_dir / "02_two_ransac_planes.png",
        [
            {"label": "ROI residual", "points": roi_xyz[residual_indices], "color": "#bdbdbd", "alpha": 0.22, "size": 0.12, "max_points": args.max_plot_points},
            {"label": "plane 1", "points": roi_xyz[planes[0]["inlier_indices"]], "color": "#147df5", "alpha": 0.8, "size": 0.22, "max_points": args.max_plot_points},
            {"label": "plane 2", "points": roi_xyz[planes[1]["inlier_indices"]], "color": "#ff9500", "alpha": 0.8, "size": 0.22, "max_points": args.max_plot_points},
        ],
        "Two-plane RANSAC result",
    )
    plot_three_views(
        output_dir / "03_floor_removed_views.png",
        [
            {"label": "floor removed", "points": floor_removed_xyz, "color": "#9b9b9b", "alpha": 0.35, "size": 0.12, "max_points": args.max_plot_points},
            {"label": "classified floor", "points": roi_xyz[floor_plane["inlier_indices"]], "color": "#ff3b30", "alpha": 0.75, "size": 0.22, "max_points": args.max_plot_points},
            {"label": "board RANSAC plane", "points": roi_xyz[board_plane["inlier_indices"]], "color": "#147df5", "alpha": 0.85, "size": 0.22, "max_points": args.max_plot_points},
        ],
        "Floor classification and removal",
    )
    plot_three_views(
        output_dir / "04_board_normal_band_views.png",
        [
            {"label": "floor removed", "points": floor_removed_xyz, "color": "#bdbdbd", "alpha": 0.22, "size": 0.1, "max_points": args.max_plot_points},
            {"label": f"board normal band +/-{board_band_m:.3f}m", "points": board_band_xyz, "color": "#ff2f92", "alpha": 0.8, "size": 0.22, "max_points": args.max_plot_points},
            {"label": "board RANSAC plane", "points": roi_xyz[board_plane["inlier_indices"]], "color": "#147df5", "alpha": 0.55, "size": 0.22, "max_points": args.max_plot_points},
        ],
        "Final passthrough along selected board-plane normal",
    )
    plot_distance_histogram(
        output_dir / "05_board_signed_distance_histogram.png",
        board_distances,
        board_band_m,
    )
    plot_plane_edge_detection_2d(
        output_dir / "06_angular_gap_edge_points_2d.png",
        edge_source_2d,
        edge_2d,
        f"Angular gap edge candidates >= {args.angular_gap_threshold_deg:.0f}deg",
    )
    plot_lidar_edge_lines_2d(
        output_dir / "07_lidar_edge_lines_2d.png",
        edge_source_2d,
        edge_2d,
        edge_lines,
        unused_edge_indices,
        "LiDAR board boundary line fitting in board-plane coordinates",
    )
    plot_lidar_edge_lines_3d_views(
        output_dir / "08_lidar_edge_lines_3d_views.png",
        board_band_xyz,
        edge_xyz,
        line_segments_3d,
        "LiDAR angular-gap boundary edges and fitted 3D lines",
        args.max_plot_points,
    )

    edge_line_summaries = []
    for line, segment_3d in zip(edge_lines, line_segments_3d):
        edge_line_summaries.append(
            {
                "name": line["name"],
                "inlier_count": line["inlier_count"],
                "length_m": line["length_m"],
                "centroid_2d": line["centroid_2d"].astype(float).tolist(),
                "direction_2d": line["direction_2d"].astype(float).tolist(),
                "normal_2d": line["normal_2d"].astype(float).tolist(),
                "c_2d": float(line["c_2d"]),
                "endpoints_2d": line["endpoints_2d"].astype(float).tolist(),
                "point_3d": segment_3d[0].astype(float).tolist(),
                "direction_3d": ((segment_3d[1] - segment_3d[0]) / np.linalg.norm(segment_3d[1] - segment_3d[0])).astype(float).tolist(),
                "endpoints_3d": segment_3d.astype(float).tolist(),
            }
        )

    matching_contract = {
        "answer_to_point_vs_line_question": (
            "Use LiDAR points against camera mathematical plane/line targets, plus vector alignment terms. "
            "This is not a LiDAR point-to-image-point or corner-to-corner matching pipeline."
        ),
        "lidar_role": {
            "board_plane_points": "Source points for point-to-camera-plane residual after applying T_camera_lidar.",
            "edge_points_by_line": "Source points for point-to-corresponding-camera-line residual after applying T_camera_lidar.",
            "plane_normal_and_line_directions": "Vector features for rotation consistency and initialization.",
        },
        "camera_role_expected_next": {
            "plane": "Camera-frame target plane from process_board_image.py PnP geometry.",
            "outer_lines": "Camera-frame target outer border lines from process_board_image.py PnP geometry.",
        },
        "residual_types": [
            "point_to_plane: transformed LiDAR board points -> camera board plane",
            "point_to_line: transformed LiDAR edge points -> camera outer border lines",
            "vector_alignment: transformed LiDAR plane normal / line directions -> camera normal / line directions",
        ],
        "line_correspondence_note": (
            "LiDAR edge_line_N outputs are unordered fitted boundary lines. "
            "The next calibration stage must assign them to camera top/right/bottom/left lines by length, direction, initial extrinsic, or permutation scoring."
        ),
        "not_used_as_primary_residual": [
            "point_to_point corner matching",
            "raw LiDAR point to raw image pixel matching",
        ],
    }
    lidar_feature_lines = []
    for i, line_summary in enumerate(edge_line_summaries, start=1):
        lidar_feature_lines.append(
            {
                **line_summary,
                "edge_inlier_pcd": f"07_edge_line_{i}_inliers.pcd",
                "source_role": "lidar_edge_points_for_point_to_camera_line_residual",
            }
        )
    lidar_features = {
        "coordinate_frame": "lidar",
        "source": "segment_lidar_planes.py",
        "dataset_dir": str(dataset_dir),
        "input_pcd": str(input_path),
        "matching_contract": matching_contract,
        "plane": {
            "normal_unit": board_plane["normal"].astype(float).tolist(),
            "d_m": float(board_plane["d"]),
            "equation": "normal_unit dot X_lidar + d_m = 0",
            "source_role": "lidar_board_plane_points_for_point_to_camera_plane_residual",
            "board_normal_band_pcd": "04_board_normal_band_cloud.pcd",
            "ransac_plane_inlier_pcd": f"{1 if board_summary['name'] == 'plane_1' else 2:02d}_{board_summary['name']}_inliers.pcd",
        },
        "edge_candidates": {
            "angular_gap_edge_pcd": "06_angular_gap_edge_cloud.pcd",
            "edge_source_downsampled_pcd": "05_edge_source_downsampled_cloud.pcd",
            "threshold_deg": args.angular_gap_threshold_deg,
            "radius_m": args.angular_gap_radius_m,
            "min_neighbors": args.angular_gap_min_neighbors,
        },
        "outer_line_features_lidar": lidar_feature_lines,
    }
    lidar_feature_file = output_dir / "lidar_features_for_calibration.json"
    lidar_feature_file.write_text(json.dumps(lidar_features, indent=2), encoding="utf-8")

    pcd_output_files = [
        "00_coarse_roi_cloud.pcd",
        "01_plane_1_inliers.pcd",
        "02_plane_2_inliers.pcd",
        "03_floor_removed_cloud.pcd",
        "04_board_normal_band_cloud.pcd",
        "05_edge_source_downsampled_cloud.pcd",
        "06_angular_gap_edge_cloud.pcd",
    ]
    pcd_output_files.extend(f"07_edge_line_{i + 1}_inliers.pcd" for i in range(len(edge_lines)))
    visualization_output_files = [
        "01_coarse_roi_views.png",
        "02_two_ransac_planes.png",
        "03_floor_removed_views.png",
        "04_board_normal_band_views.png",
        "05_board_signed_distance_histogram.png",
        "06_angular_gap_edge_points_2d.png",
        "07_lidar_edge_lines_2d.png",
        "08_lidar_edge_lines_3d_views.png",
    ]

    summary = {
        "dataset_dir": str(dataset_dir),
        "input_pcd": str(input_path),
        "pcd_backend": {
            "library": "open3d",
            "version": o3d.__version__,
        },
        "coarse_filter": {
            "purpose": "Initial ROI only. Final board filtering uses board-plane normal distance, not z-axis distance.",
            "x_range_m": list(x_range),
            "y_range_m": list(y_range),
            "z_range_m": list(z_range),
            "min_origin_distance_m": args.min_origin_distance_m,
            "points_before_origin_filter": int(len(roi_before_origin_filter)),
            "removed_origin_near_points": int(len(roi_before_origin_filter) - len(roi_xyz)),
        },
        "ransac": {
            "plane_prior_count": 2,
            "distance_threshold_m": args.ransac_distance_threshold,
            "ransac_n": args.ransac_n,
            "iterations": args.ransac_iterations,
        },
        "classification_rule": {
            "floor": "Among the two RANSAC planes, choose the one whose inlier points have the larger p95 distance from the LiDAR origin.",
            "floor_plane_name": floor_summary["name"],
            "board_plane_name": board_summary["name"],
        },
        "board_normal_band_filter": {
            "source_plane": board_summary["name"],
            "mode": args.band_mode,
            "band_m": board_band_m,
            "fixed_band_m": args.board_normal_band_m,
            "sigma_multiplier": args.sigma_multiplier,
            "min_band_m": args.min_board_normal_band_m,
            "max_band_m": args.max_board_normal_band_m,
            "uses_z_axis": False,
            "signed_distance_equation": "normal_unit dot X_lidar + d_m",
            "signed_distance_stats": board_distance_stats,
        },
        "calibration_matching_contract": matching_contract,
        "lidar_feature_export": {
            "file": lidar_feature_file.name,
            "coordinate_frame": "lidar",
            "contains": [
                "LiDAR board plane source points and plane normal",
                "LiDAR angular-gap edge points grouped by fitted line",
                "point-to-plane / point-to-line matching contract",
            ],
        },
        "lidar_boundary_extraction": {
            "method": "FAST-Calib style angular gap on the selected board plane, adapted for outer checkerboard boundaries.",
            "hole_board_threshold_note": "The original low angular threshold for holes is not used here.",
            "outer_boundary_prior": {
                "expected_straight_edge_gap_deg": 180.0,
                "expected_corner_gap_deg": 270.0,
                "threshold_deg": args.angular_gap_threshold_deg,
            },
            "plane_projection": {
                "origin_3d": basis_origin.astype(float).tolist(),
                "basis_u_3d": basis_u.astype(float).tolist(),
                "basis_v_3d": basis_v.astype(float).tolist(),
                "normal_3d": board_plane["normal"].astype(float).tolist(),
            },
            "angular_gap": {
                "source_points": "04_board_normal_band_cloud.pcd",
                "voxel_size_m": args.edge_voxel_size_m,
                "radius_m": args.angular_gap_radius_m,
                "threshold_deg": args.angular_gap_threshold_deg,
                "min_neighbors": args.angular_gap_min_neighbors,
                "source_downsampled_points": int(len(edge_source_xyz)),
                "edge_points": int(len(edge_xyz)),
                "edge_ratio": float(len(edge_xyz) / len(edge_source_xyz)) if len(edge_source_xyz) else 0.0,
                "edge_max_gap_deg_stats": {
                    "min": float(np.min(edge_gaps_deg)) if len(edge_gaps_deg) else None,
                    "median": float(np.median(edge_gaps_deg)) if len(edge_gaps_deg) else None,
                    "max": float(np.max(edge_gaps_deg)) if len(edge_gaps_deg) else None,
                },
                "edge_neighbor_count_stats": {
                    "min": int(np.min(edge_neighbor_counts)) if len(edge_neighbor_counts) else None,
                    "median": float(np.median(edge_neighbor_counts)) if len(edge_neighbor_counts) else None,
                    "max": int(np.max(edge_neighbor_counts)) if len(edge_neighbor_counts) else None,
                },
            },
            "line_fitting": {
                "method": "sequential 2D RANSAC lines on angular-gap edge candidates",
                "requested_line_count": args.edge_line_count,
                "fitted_line_count": len(edge_lines),
                "distance_threshold_m": args.edge_line_distance_threshold_m,
                "min_inliers": args.edge_line_min_inliers,
                "iterations": args.edge_line_ransac_iterations,
                "unused_edge_candidates": int(len(unused_edge_indices)),
                "lines": edge_line_summaries,
            },
        },
        "counts": {
            "raw_points": int(len(raw_xyz)),
            "coarse_roi_points_before_origin_filter": int(len(roi_before_origin_filter)),
            "coarse_roi_points": int(len(roi_xyz)),
            "plane_1_inliers": int(len(planes[0]["inlier_indices"])),
            "plane_2_inliers": int(len(planes[1]["inlier_indices"])),
            "classified_floor_points": int(len(floor_plane["inlier_indices"])),
            "floor_removed_points": int(len(floor_removed_xyz)),
            "board_normal_band_points": int(len(board_band_xyz)),
            "board_normal_band_ratio_of_roi": float(len(board_band_xyz) / len(roi_xyz)),
            "edge_source_downsampled_points": int(len(edge_source_xyz)),
            "angular_gap_edge_points": int(len(edge_xyz)),
            "fitted_edge_lines": int(len(edge_lines)),
        },
        "planes": plane_summaries,
        "selected_floor_plane": floor_summary,
        "selected_board_plane": board_summary,
        "raw_xyz_stats": axis_stats(raw_xyz),
        "coarse_roi_xyz_stats": axis_stats(roi_xyz),
        "floor_removed_xyz_stats": axis_stats(floor_removed_xyz),
            "board_normal_band_xyz_stats": axis_stats(board_band_xyz),
        "output_files": pcd_output_files + visualization_output_files + [
            "lidar_features_for_calibration.json",
            "summary.json",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"wrote: {output_dir}")
    print(f"coarse_roi_points: {len(roi_xyz)}")
    print(f"plane_1_inliers: {len(planes[0]['inlier_indices'])}")
    print(f"plane_2_inliers: {len(planes[1]['inlier_indices'])}")
    print(f"floor_plane: {floor_summary['name']}")
    print(f"board_plane: {board_summary['name']}")
    print(f"board_normal_band_points: {len(board_band_xyz)}")
    print(f"angular_gap_edge_points: {len(edge_xyz)}")
    print(f"fitted_edge_lines: {len(edge_lines)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Find two LiDAR planes, remove floor, then filter around board-plane normal")
    parser.add_argument("--dataset-dir", default="lidar_calib/lidar_calib_1")
    parser.add_argument("--input-name", default="accumulated_cloud.pcd")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=3.0)
    parser.add_argument("--y-min", type=float, default=-1.0)
    parser.add_argument("--y-max", type=float, default=1.0)
    parser.add_argument("--z-min", type=float, default=-2.0)
    parser.add_argument("--z-max", type=float, default=2.0)
    parser.add_argument("--min-origin-distance-m", type=float, default=0.05)
    parser.add_argument("--ransac-distance-threshold", type=float, default=0.03)
    parser.add_argument("--ransac-n", type=int, default=3)
    parser.add_argument("--ransac-iterations", type=int, default=2000)
    parser.add_argument("--band-mode", choices=("fixed", "sigma"), default="fixed")
    parser.add_argument("--board-normal-band-m", type=float, default=0.10)
    parser.add_argument("--sigma-multiplier", type=float, default=3.0)
    parser.add_argument("--min-board-normal-band-m", type=float, default=0.005)
    parser.add_argument("--max-board-normal-band-m", type=float, default=0.05)
    parser.add_argument("--edge-voxel-size-m", type=float, default=0.008)
    parser.add_argument("--angular-gap-radius-m", type=float, default=0.03)
    parser.add_argument("--angular-gap-threshold-deg", type=float, default=100.0)
    parser.add_argument("--angular-gap-min-neighbors", type=int, default=6)
    parser.add_argument("--edge-line-count", type=int, default=4)
    parser.add_argument("--edge-line-distance-threshold-m", type=float, default=0.015)
    parser.add_argument("--edge-line-min-inliers", type=int, default=40)
    parser.add_argument("--edge-line-ransac-iterations", type=int, default=1200)
    parser.add_argument("--edge-line-ransac-seed", type=int, default=11)
    parser.add_argument("--max-plot-points", type=int, default=220000)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
