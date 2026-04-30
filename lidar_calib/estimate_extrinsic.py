import argparse
import itertools
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


CAMERA_SIDES = ("top", "right", "bottom", "left")
CAMERA_CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
CORNER_SIDE_PAIRS = {
    "top_left": ("top", "left"),
    "top_right": ("top", "right"),
    "bottom_right": ("bottom", "right"),
    "bottom_left": ("bottom", "left"),
}
VIEW_SPECS = [
    ((0, 1), ("x [m]", "y [m]"), "camera XY"),
    ((0, 2), ("x [m]", "z [m]"), "camera XZ"),
    ((1, 2), ("y [m]", "z [m]"), "camera YZ"),
]
SIDE_HEX = {
    "top": "#ff3b30",
    "right": "#147df5",
    "bottom": "#34c759",
    "left": "#ff9500",
}
SIDE_RGB = {
    "top": np.array([1.0, 0.231, 0.188], dtype=np.float64),
    "right": np.array([0.078, 0.490, 0.961], dtype=np.float64),
    "bottom": np.array([0.204, 0.780, 0.349], dtype=np.float64),
    "left": np.array([1.0, 0.584, 0.0], dtype=np.float64),
}
SIDE_BGR_255 = {
    "top": (48, 59, 255),
    "right": (245, 125, 20),
    "bottom": (89, 199, 52),
    "left": (0, 149, 255),
}
BOARD_RGB = np.array([0.62, 0.62, 0.62], dtype=np.float64)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_xyz(path):
    pcd = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pcd.points, dtype=np.float64)
    if xyz.size == 0:
        raise RuntimeError(f"Open3D loaded no points from: {path}")
    return xyz


def write_colored_pcd(path, xyz, rgb):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0))
    o3d.io.write_point_cloud(str(path), pcd, write_ascii=False, compressed=True)


def sample_points(xyz, max_points, seed):
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) <= max_points:
        return xyz
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(xyz), size=max_points, replace=False)
    return xyz[np.sort(indices)]


def sample_rows(*arrays, max_rows, seed):
    if not arrays:
        return []
    count = len(arrays[0])
    if count <= max_rows:
        return arrays
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(count, size=max_rows, replace=False))
    return tuple(np.asarray(array)[indices] for array in arrays)


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("Cannot normalize near-zero vector")
    return v / norm


def closest_point_between_lines(line_a, line_b):
    p1 = np.asarray(line_a["point_3d"], dtype=np.float64)
    d1 = normalize(line_a["direction_3d"])
    p2 = np.asarray(line_b["point_3d"], dtype=np.float64)
    d2 = normalize(line_b["direction_3d"])

    a = float(d1 @ d1)
    b = float(d1 @ d2)
    c = float(d2 @ d2)
    w0 = p1 - p2
    d = float(d1 @ w0)
    e = float(d2 @ w0)
    denom = a * c - b * b
    if abs(denom) < 1e-10:
        return None

    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    q1 = p1 + s * d1
    q2 = p2 + t * d2
    return 0.5 * (q1 + q2)


def lidar_corners_from_assignment(assignment):
    corners = {}
    for corner_name, (side_a, side_b) in CORNER_SIDE_PAIRS.items():
        point = closest_point_between_lines(assignment[side_a], assignment[side_b])
        if point is None:
            return None
        corners[corner_name] = point
    return corners


def kabsch_transform(source_points, target_points):
    source = np.asarray(source_points, dtype=np.float64)
    target = np.asarray(target_points, dtype=np.float64)
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_zero = source - source_center
    target_zero = target - target_center
    h = source_zero.T @ target_zero
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = target_center - r @ source_center
    return r, t


def transform_points(r, t, points):
    return (r @ np.asarray(points, dtype=np.float64).T).T + np.asarray(t, dtype=np.float64).reshape(1, 3)


def line_distance_vectors(points_camera, line):
    point = np.asarray(line["point_m"], dtype=np.float64)
    direction = normalize(line["direction_unit"])
    return np.cross(points_camera - point.reshape(1, 3), direction.reshape(1, 3))


def plane_signed_distances(points_camera, plane):
    normal = normalize(plane["normal_unit"])
    d = float(plane["d_m"])
    return points_camera @ normal + d


def residual_vector(
    params,
    camera_features,
    lidar_features,
    board_points_lidar,
    line_points_lidar,
    assignment_names,
    plane_weight,
    line_weight,
    vector_weight,
):
    r, _ = cv2.Rodrigues(np.asarray(params[:3], dtype=np.float64))
    t = np.asarray(params[3:6], dtype=np.float64)
    residuals = []

    board_camera = transform_points(r, t, board_points_lidar)
    plane_residual = plane_signed_distances(board_camera, camera_features["plane"])
    residuals.append(plane_weight * plane_residual)

    camera_lines = camera_features["outer_lines_camera"]
    lidar_lines_by_name = {line["name"]: line for line in lidar_features["outer_line_features_lidar"]}
    for camera_side in CAMERA_SIDES:
        lidar_name = assignment_names[camera_side]
        points_camera = transform_points(r, t, line_points_lidar[lidar_name])
        line_residual = line_distance_vectors(points_camera, camera_lines[camera_side]).reshape(-1)
        residuals.append(line_weight * line_residual)

        lidar_direction = normalize(lidar_lines_by_name[lidar_name]["direction_3d"])
        camera_direction = normalize(camera_lines[camera_side]["direction_unit"])
        transformed_direction = normalize(r @ lidar_direction)
        if transformed_direction @ camera_direction < 0:
            camera_direction = -camera_direction
        residuals.append(vector_weight * np.cross(transformed_direction, camera_direction))

    lidar_normal = normalize(lidar_features["plane"]["normal_unit"])
    camera_normal = normalize(camera_features["plane"]["normal_unit"])
    transformed_normal = normalize(r @ lidar_normal)
    if transformed_normal @ camera_normal < 0:
        camera_normal = -camera_normal
    residuals.append(vector_weight * np.cross(transformed_normal, camera_normal))

    return np.concatenate([np.atleast_1d(item) for item in residuals])


def residual_stats(params, camera_features, lidar_features, board_points_lidar, line_points_lidar, assignment_names):
    r, _ = cv2.Rodrigues(np.asarray(params[:3], dtype=np.float64))
    t = np.asarray(params[3:6], dtype=np.float64)
    board_camera = transform_points(r, t, board_points_lidar)
    plane_distance = plane_signed_distances(board_camera, camera_features["plane"])

    line_stats = {}
    camera_lines = camera_features["outer_lines_camera"]
    for camera_side in CAMERA_SIDES:
        lidar_name = assignment_names[camera_side]
        points_camera = transform_points(r, t, line_points_lidar[lidar_name])
        distance_vectors = line_distance_vectors(points_camera, camera_lines[camera_side])
        distances = np.linalg.norm(distance_vectors, axis=1)
        line_stats[camera_side] = {
            "lidar_line": lidar_name,
            "count": int(len(distances)),
            "rms_m": float(np.sqrt(np.mean(distances**2))),
            "median_m": float(np.median(distances)),
            "p95_m": float(np.percentile(distances, 95)),
            "max_m": float(np.max(distances)),
        }

    return {
        "point_to_plane": {
            "count": int(len(plane_distance)),
            "rms_m": float(np.sqrt(np.mean(plane_distance**2))),
            "median_abs_m": float(np.median(np.abs(plane_distance))),
            "p95_abs_m": float(np.percentile(np.abs(plane_distance), 95)),
            "max_abs_m": float(np.max(np.abs(plane_distance))),
        },
        "point_to_line": line_stats,
    }


def optimize_extrinsic(
    initial_r,
    initial_t,
    camera_features,
    lidar_features,
    board_points_lidar,
    line_points_lidar,
    assignment_names,
    args,
):
    rvec, _ = cv2.Rodrigues(initial_r)
    params = np.concatenate([rvec.reshape(3), np.asarray(initial_t, dtype=np.float64).reshape(3)])
    damping = args.lm_damping
    eps = args.numeric_jacobian_eps

    current = residual_vector(
        params,
        camera_features,
        lidar_features,
        board_points_lidar,
        line_points_lidar,
        assignment_names,
        args.plane_weight,
        args.line_weight,
        args.vector_weight,
    )
    current_cost = 0.5 * float(current @ current)
    history = [{"iteration": 0, "cost": current_cost, "rms": float(np.sqrt(np.mean(current**2)))}]

    for iteration in range(1, args.max_iterations + 1):
        jac = np.empty((len(current), 6), dtype=np.float64)
        for j in range(6):
            step = np.zeros(6, dtype=np.float64)
            step[j] = eps
            stepped = residual_vector(
                params + step,
                camera_features,
                lidar_features,
                board_points_lidar,
                line_points_lidar,
                assignment_names,
                args.plane_weight,
                args.line_weight,
                args.vector_weight,
            )
            jac[:, j] = (stepped - current) / eps

        lhs = jac.T @ jac + damping * np.eye(6)
        rhs = -(jac.T @ current)
        try:
            delta = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

        accepted = False
        for _ in range(8):
            candidate_params = params + delta
            candidate = residual_vector(
                candidate_params,
                camera_features,
                lidar_features,
                board_points_lidar,
                line_points_lidar,
                assignment_names,
                args.plane_weight,
                args.line_weight,
                args.vector_weight,
            )
            candidate_cost = 0.5 * float(candidate @ candidate)
            if candidate_cost < current_cost:
                params = candidate_params
                current = candidate
                current_cost = candidate_cost
                damping = max(damping * 0.4, 1e-12)
                accepted = True
                break
            damping *= 5.0
            delta *= 0.5

        history.append(
            {
                "iteration": iteration,
                "cost": current_cost,
                "rms": float(np.sqrt(np.mean(current**2))),
                "accepted": accepted,
                "step_norm": float(np.linalg.norm(delta)),
                "damping": float(damping),
            }
        )
        if np.linalg.norm(delta) < args.convergence_step_norm:
            break
        if not accepted and np.linalg.norm(delta) < args.convergence_step_norm * 10.0:
            break

    final_r, _ = cv2.Rodrigues(params[:3])
    return final_r, params[3:6], history


def candidate_axis_plausibility(r):
    # Typical setup here is LiDAR x forward -> camera z forward,
    # LiDAR z up -> camera y negative, LiDAR y left -> camera x negative.
    terms = {
        "camera_z_from_lidar_x": float(r[2, 0]),
        "camera_y_from_lidar_z": float(r[1, 2]),
        "camera_x_from_lidar_y": float(r[0, 1]),
    }
    penalty = 0.0
    penalty += max(0.0, 0.55 - terms["camera_z_from_lidar_x"])
    penalty += max(0.0, terms["camera_y_from_lidar_z"] + 0.55)
    penalty += max(0.0, terms["camera_x_from_lidar_y"] + 0.55)
    return penalty, terms


def make_initial_candidates(camera_features, lidar_features, board_points_lidar, line_points_lidar, max_candidates):
    lidar_lines = lidar_features["outer_line_features_lidar"]
    camera_corner_points = np.asarray(
        [camera_features["outer_corners_camera_m"][name] for name in CAMERA_CORNERS],
        dtype=np.float64,
    )
    candidates = []

    for perm in itertools.permutations(lidar_lines, 4):
        assignment = dict(zip(CAMERA_SIDES, perm))
        corners = lidar_corners_from_assignment(assignment)
        if corners is None:
            continue
        lidar_corner_points = np.asarray([corners[name] for name in CAMERA_CORNERS], dtype=np.float64)
        r, t = kabsch_transform(lidar_corner_points, camera_corner_points)
        transformed_corners = transform_points(r, t, lidar_corner_points)
        corner_errors = np.linalg.norm(transformed_corners - camera_corner_points, axis=1)
        assignment_names = {side: assignment[side]["name"] for side in CAMERA_SIDES}
        stats = residual_stats(
            np.concatenate([cv2.Rodrigues(r)[0].reshape(3), t]),
            camera_features,
            lidar_features,
            board_points_lidar,
            line_points_lidar,
            assignment_names,
        )
        line_rms = np.mean([item["rms_m"] for item in stats["point_to_line"].values()])
        length_error = 0.0
        for side in CAMERA_SIDES:
            length_error += abs(float(assignment[side]["length_m"]) - float(camera_features["outer_lines_camera"][side]["length_m"]))
        axis_penalty, axis_terms = candidate_axis_plausibility(r)
        data_score = float(np.sqrt(np.mean(corner_errors**2)) + stats["point_to_plane"]["rms_m"] + line_rms + 0.05 * length_error)
        total_score = data_score + 0.2 * axis_penalty
        candidates.append(
            {
                "assignment_names": assignment_names,
                "r": r,
                "t": t,
                "corner_rms_m": float(np.sqrt(np.mean(corner_errors**2))),
                "point_to_plane_rms_m": stats["point_to_plane"]["rms_m"],
                "mean_point_to_line_rms_m": float(line_rms),
                "length_error_sum_m": float(length_error),
                "axis_penalty": float(axis_penalty),
                "axis_terms": axis_terms,
                "data_score": data_score,
                "total_score": total_score,
            }
        )

    candidates.sort(key=lambda item: item["total_score"])
    return candidates[:max_candidates]


def matrix_to_list(r, t):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = r
    transform[:3, 3] = t
    return transform.astype(float).tolist()


def inverse_transform(r, t):
    inv_r = r.T
    inv_t = -(inv_r @ t)
    return inv_r, inv_t


def plot_camera_lidar_overlay(path, camera_features, lidar_features, r, t, board_points, line_points, assignment_names, max_points):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    fig.suptitle("Extrinsic fit: transformed LiDAR features in camera frame", fontsize=13)

    board_camera = sample_points(transform_points(r, t, board_points), max_points, 101)
    line_camera_points = {}
    for side in CAMERA_SIDES:
        lidar_name = assignment_names[side]
        line_camera_points[side] = transform_points(r, t, line_points[lidar_name])

    camera_lines = camera_features["outer_lines_camera"]
    camera_segments = [np.asarray(camera_lines[side]["endpoints_m"], dtype=np.float64) for side in CAMERA_SIDES]

    all_points = [board_camera] + list(line_camera_points.values()) + camera_segments
    merged = np.vstack([item for item in all_points if len(item) > 0])

    for ax, (axis_pair, labels, title) in zip(axes, VIEW_SPECS):
        ax.scatter(
            board_camera[:, axis_pair[0]],
            board_camera[:, axis_pair[1]],
            s=0.15,
            c="#bdbdbd",
            alpha=0.22,
            linewidths=0,
            label="transformed LiDAR board points",
        )
        for side in CAMERA_SIDES:
            points = line_camera_points[side]
            ax.scatter(
                points[:, axis_pair[0]],
                points[:, axis_pair[1]],
                s=0.45,
                c=SIDE_HEX[side],
                alpha=0.7,
                linewidths=0,
                label=f"LiDAR edge points -> {side}",
            )
        for side, segment in zip(CAMERA_SIDES, camera_segments):
            ax.plot(
                segment[:, axis_pair[0]],
                segment[:, axis_pair[1]],
                color=SIDE_HEX[side],
                linewidth=1.8,
                label=f"camera {side} line",
            )
        mins = merged[:, axis_pair].min(axis=0)
        maxs = merged[:, axis_pair].max(axis=0)
        center = 0.5 * (mins + maxs)
        half = 0.55 * max(float(np.max(maxs - mins)), 1e-6)
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.grid(True, linewidth=0.35, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def transformed_lidar_line_segment(lidar_features, lidar_name, r, t):
    line = next(item for item in lidar_features["outer_line_features_lidar"] if item["name"] == lidar_name)
    endpoints = np.asarray(line["endpoints_3d"], dtype=np.float64)
    return transform_points(r, t, endpoints)


def plot_line_correspondence(path, camera_features, lidar_features, r, t, line_points, assignment_names, final_stats):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=150)
    fig.suptitle("Line correspondence: camera border targets vs transformed LiDAR fitted lines", fontsize=13)

    camera_lines = camera_features["outer_lines_camera"]
    lidar_segments = {
        side: transformed_lidar_line_segment(lidar_features, assignment_names[side], r, t)
        for side in CAMERA_SIDES
    }
    lidar_edge_points_camera = {
        side: transform_points(r, t, line_points[assignment_names[side]])
        for side in CAMERA_SIDES
    }
    all_geometry = []
    for side in CAMERA_SIDES:
        all_geometry.append(np.asarray(camera_lines[side]["endpoints_m"], dtype=np.float64))
        all_geometry.append(lidar_segments[side])
        all_geometry.append(lidar_edge_points_camera[side])
    merged = np.vstack(all_geometry)

    for ax, (axis_pair, labels, title) in zip(axes, VIEW_SPECS):
        for side in CAMERA_SIDES:
            color = SIDE_HEX[side]
            camera_segment = np.asarray(camera_lines[side]["endpoints_m"], dtype=np.float64)
            lidar_segment = lidar_segments[side]
            edge_points = lidar_edge_points_camera[side]
            ax.scatter(
                edge_points[:, axis_pair[0]],
                edge_points[:, axis_pair[1]],
                s=0.7,
                c=color,
                alpha=0.35,
                linewidths=0,
                label=f"LiDAR {assignment_names[side]} -> {side} points",
            )
            ax.plot(
                camera_segment[:, axis_pair[0]],
                camera_segment[:, axis_pair[1]],
                color=color,
                linewidth=2.1,
                label=f"camera {side} target",
            )
            ax.plot(
                lidar_segment[:, axis_pair[0]],
                lidar_segment[:, axis_pair[1]],
                color=color,
                linewidth=1.7,
                linestyle="--",
                label=f"LiDAR fitted {assignment_names[side]}",
            )

        mins = merged[:, axis_pair].min(axis=0)
        maxs = merged[:, axis_pair].max(axis=0)
        center = 0.5 * (mins + maxs)
        half = 0.55 * max(float(np.max(maxs - mins)), 1e-6)
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.grid(True, linewidth=0.35, alpha=0.35)

    table_lines = []
    for side in CAMERA_SIDES:
        stats = final_stats["point_to_line"][side]
        table_lines.append(f"{side}: {assignment_names[side]}, rms={stats['rms_m'] * 1000:.1f}mm")
    axes[0].text(
        0.02,
        0.02,
        "\n".join(table_lines),
        transform=axes[0].transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.84},
    )

    handles, labels = axes[0].get_legend_handles_labels()
    compact = {}
    for handle, label in zip(handles, labels):
        if "target" in label or "fitted" in label:
            compact[label] = handle
    fig.legend(compact.values(), compact.keys(), loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def build_colored_lidar_cloud(board_points, line_points, assignment_names, r=None, t=None, max_board_points=30000):
    layers_points = []
    layers_colors = []

    board_sample = sample_points(board_points, max_board_points, 307)
    if r is not None and t is not None:
        board_sample = transform_points(r, t, board_sample)
    layers_points.append(board_sample)
    layers_colors.append(np.tile(BOARD_RGB.reshape(1, 3), (len(board_sample), 1)))

    for side in CAMERA_SIDES:
        lidar_name = assignment_names[side]
        points = np.asarray(line_points[lidar_name], dtype=np.float64)
        if r is not None and t is not None:
            points = transform_points(r, t, points)
        layers_points.append(points)
        layers_colors.append(np.tile(SIDE_RGB[side].reshape(1, 3), (len(points), 1)))

    return np.vstack(layers_points), np.vstack(layers_colors)


def project_points(points_camera, camera_matrix):
    z = points_camera[:, 2]
    valid = z > 1e-6
    projected = np.full((len(points_camera), 2), np.nan, dtype=np.float64)
    normalized = points_camera[valid, :2] / z[valid, None]
    projected[valid] = normalized @ camera_matrix[:2, :2].T + camera_matrix[:2, 2]
    return projected, valid


def colorize_lidar_points_from_image(points_lidar, r, t, camera_matrix, image_bgr):
    points_camera = transform_points(r, t, points_lidar)
    uv, z_valid = project_points(points_camera, camera_matrix)
    h, w = image_bgr.shape[:2]
    finite_uv = z_valid & np.isfinite(uv).all(axis=1)
    pixel_xy = np.zeros((len(uv), 2), dtype=np.int64)
    pixel_xy[finite_uv] = np.round(uv[finite_uv]).astype(np.int64)
    in_image = (
        finite_uv
        & (pixel_xy[:, 0] >= 0)
        & (pixel_xy[:, 0] < w)
        & (pixel_xy[:, 1] >= 0)
        & (pixel_xy[:, 1] < h)
    )
    valid_pixel_xy = pixel_xy[in_image]
    bgr = image_bgr[valid_pixel_xy[:, 1], valid_pixel_xy[:, 0]].astype(np.float64)
    rgb = bgr[:, ::-1] / 255.0
    return {
        "points_lidar": np.asarray(points_lidar, dtype=np.float64)[in_image],
        "points_camera": points_camera[in_image],
        "rgb": rgb,
        "uv": uv[in_image],
        "valid_mask": in_image,
    }


def write_rgb_colorized_lidar_outputs(
    output_dir,
    dataset_dir,
    image_debug_dir,
    image_summary,
    r,
    t,
    args,
):
    source_pcd = dataset_dir / args.rgb_color_source_pcd
    if not source_pcd.exists():
        return None

    undistorted_path = image_debug_dir / "01_undistorted.png"
    image_bgr = cv2.imread(str(undistorted_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return None

    source_points_lidar = read_xyz(source_pcd)
    if args.max_rgb_color_points > 0 and len(source_points_lidar) > args.max_rgb_color_points:
        source_points_lidar = sample_points(source_points_lidar, args.max_rgb_color_points, 409)

    camera_matrix = np.asarray(image_summary["camera_matrix_undistorted"], dtype=np.float64)
    colored = colorize_lidar_points_from_image(source_points_lidar, r, t, camera_matrix, image_bgr)
    valid_count = len(colored["points_lidar"])
    if valid_count == 0:
        return {
            "source_pcd": str(source_pcd),
            "image_source": str(undistorted_path),
            "input_points": int(len(source_points_lidar)),
            "valid_colored_points": 0,
            "valid_ratio": 0.0,
            "files": [],
        }

    lidar_frame_file = output_dir / "06_rgb_colored_lidar_points_lidar_frame.pcd"
    camera_frame_file = output_dir / "07_rgb_colored_lidar_points_camera_frame.pcd"
    write_colored_pcd(lidar_frame_file, colored["points_lidar"], colored["rgb"])
    write_colored_pcd(camera_frame_file, colored["points_camera"], colored["rgb"])

    overlay = image_bgr.copy()
    overlay_uv, overlay_rgb = sample_rows(
        colored["uv"],
        colored["rgb"],
        max_rows=args.max_rgb_projection_overlay_points,
        seed=411,
    )
    for (x, y), rgb in zip(np.round(overlay_uv).astype(np.int32), overlay_rgb):
        if 0 <= x < overlay.shape[1] and 0 <= y < overlay.shape[0]:
            color_bgr = tuple(int(round(value * 255.0)) for value in rgb[::-1])
            cv2.circle(overlay, (int(x), int(y)), 1, color_bgr, -1, cv2.LINE_AA)
    cv2.putText(
        overlay,
        "RGB-colored LiDAR projection using estimated extrinsic",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    projection_file = output_dir / "08_rgb_colored_lidar_projection_on_image.png"
    cv2.imwrite(str(projection_file), overlay)

    return {
        "source_pcd": str(source_pcd),
        "image_source": str(undistorted_path),
        "coordinate_convention": "Colors are sampled from the undistorted image after projecting X_camera = R_camera_lidar @ X_lidar + t_camera_lidar.",
        "input_points": int(len(source_points_lidar)),
        "valid_colored_points": int(valid_count),
        "valid_ratio": float(valid_count / len(source_points_lidar)),
        "files": [
            lidar_frame_file.name,
            camera_frame_file.name,
            projection_file.name,
        ],
    }


def plot_image_overlay(path, image_path, image_summary, r, t, board_points, line_points, assignment_names, max_points):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    camera_matrix = np.asarray(image_summary["camera_matrix_undistorted"], dtype=np.float64)

    board_camera = sample_points(transform_points(r, t, board_points), max_points, 211)
    uv, valid = project_points(board_camera, camera_matrix)
    for x, y in np.round(uv[valid]).astype(np.int32):
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            cv2.circle(image, (int(x), int(y)), 1, (170, 170, 170), -1, cv2.LINE_AA)

    per_side_budget = max(1, max_points // len(CAMERA_SIDES))
    for side in CAMERA_SIDES:
        lidar_name = assignment_names[side]
        edge_camera = sample_points(transform_points(r, t, line_points[lidar_name]), per_side_budget, 213 + CAMERA_SIDES.index(side))
        uv, valid = project_points(edge_camera, camera_matrix)
        for x, y in np.round(uv[valid]).astype(np.int32):
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                cv2.circle(image, (int(x), int(y)), 1, SIDE_BGR_255[side], -1, cv2.LINE_AA)

    outer = np.asarray(image_summary["accepted_camera_outer_border_px"], dtype=np.float64)
    cv2.polylines(image, [np.round(outer).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        image,
        "colored: transformed LiDAR edge points by matched side, white: camera border target",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), image)
    return True


def line_correspondence_summary(camera_features, lidar_features, assignment_names, final_stats):
    lidar_by_name = {line["name"]: line for line in lidar_features["outer_line_features_lidar"]}
    summary = {}
    for side in CAMERA_SIDES:
        lidar_name = assignment_names[side]
        camera_length = float(camera_features["outer_lines_camera"][side]["length_m"])
        lidar_length = float(lidar_by_name[lidar_name]["length_m"])
        summary[side] = {
            "camera_target_line": side,
            "lidar_fitted_line": lidar_name,
            "camera_length_m": camera_length,
            "lidar_length_m": lidar_length,
            "length_error_m": float(lidar_length - camera_length),
            "point_to_line_rms_m": final_stats["point_to_line"][side]["rms_m"],
            "point_to_line_p95_m": final_stats["point_to_line"][side]["p95_m"],
            "point_count": final_stats["point_to_line"][side]["count"],
        }
    return summary


def write_report(path, result):
    lines = []
    lines.append("# Extrinsic Calibration Result")
    lines.append("")
    lines.append(f"Convention: `{result['convention']}`")
    lines.append("")
    lines.append("## Selected Line Matching")
    for side, item in result["line_correspondence"].items():
        lines.append(
            f"- `{side}` <- `{item['lidar_fitted_line']}`: "
            f"camera {item['camera_length_m']:.4f} m, "
            f"LiDAR {item['lidar_length_m']:.4f} m, "
            f"length error {item['length_error_m'] * 1000:.1f} mm, "
            f"point-to-line RMS {item['point_to_line_rms_m'] * 1000:.1f} mm"
        )
    lines.append("")
    plane = result["residuals_final"]["point_to_plane"]
    lines.append("## Residuals")
    lines.append(
        f"- Point-to-plane RMS: {plane['rms_m'] * 1000:.2f} mm "
        f"(p95 abs {plane['p95_abs_m'] * 1000:.2f} mm)"
    )
    for side, stats in result["residuals_final"]["point_to_line"].items():
        lines.append(
            f"- `{side}` point-to-line RMS: {stats['rms_m'] * 1000:.2f} mm "
            f"(p95 {stats['p95_m'] * 1000:.2f} mm)"
        )
    rgb_summary = result.get("rgb_colorized_lidar_points")
    if rgb_summary:
        lines.append("")
        lines.append("## RGB Colorized LiDAR")
        lines.append(
            f"- Source PCD: `{rgb_summary['source_pcd']}`"
        )
        lines.append(
            f"- Image source: `{rgb_summary['image_source']}`"
        )
        lines.append(
            f"- Colored valid points: {rgb_summary['valid_colored_points']} / "
            f"{rgb_summary['input_points']} ({rgb_summary['valid_ratio'] * 100:.2f}%)"
        )
    lines.append("")
    lines.append("## R Camera From LiDAR")
    lines.append("```text")
    for row in result["extrinsic_camera_from_lidar"]["R"]:
        lines.append(" ".join(f"{value: .9f}" for value in row))
    lines.append("```")
    lines.append("")
    t = result["extrinsic_camera_from_lidar"]["t_m"]
    lines.append(f"t_camera_lidar_m: `[{t[0]:.9f}, {t[1]:.9f}, {t[2]:.9f}]`")
    lines.append("")
    lines.append("## Outputs")
    for output in result["output_files"]:
        lines.append(f"- `{output}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    dataset_dir = Path(args.dataset_dir)
    image_debug_dir = Path(args.image_debug_dir) if args.image_debug_dir else dataset_dir / "image_processing_debug"
    lidar_debug_dir = Path(args.lidar_debug_dir) if args.lidar_debug_dir else dataset_dir / "plane_filter_debug_sigma3"
    output_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "extrinsic_debug"
    output_dir.mkdir(parents=True, exist_ok=True)

    camera_features = read_json(image_debug_dir / "camera_features_for_calibration.json")
    lidar_features = read_json(lidar_debug_dir / "lidar_features_for_calibration.json")
    image_summary = read_json(image_debug_dir / "summary.json")

    board_points = read_xyz(lidar_debug_dir / lidar_features["plane"]["board_normal_band_pcd"])
    board_points_sampled = sample_points(board_points, args.max_board_points, 17)

    line_points = {}
    for line in lidar_features["outer_line_features_lidar"]:
        line_points[line["name"]] = sample_points(
            read_xyz(lidar_debug_dir / line["edge_inlier_pcd"]),
            args.max_line_points_per_line,
            37 + len(line_points),
        )

    initial_candidates = make_initial_candidates(
        camera_features,
        lidar_features,
        board_points_sampled,
        line_points,
        args.keep_candidate_count,
    )
    if not initial_candidates:
        raise RuntimeError("No valid line correspondence candidates were generated")

    best_initial = initial_candidates[0]
    r_initial = best_initial["r"]
    t_initial = best_initial["t"]
    assignment_names = best_initial["assignment_names"]

    r_final, t_final, optimization_history = optimize_extrinsic(
        r_initial,
        t_initial,
        camera_features,
        lidar_features,
        board_points_sampled,
        line_points,
        assignment_names,
        args,
    )
    params_final = np.concatenate([cv2.Rodrigues(r_final)[0].reshape(3), t_final])
    final_stats = residual_stats(
        params_final,
        camera_features,
        lidar_features,
        board_points_sampled,
        line_points,
        assignment_names,
    )
    inv_r, inv_t = inverse_transform(r_final, t_final)
    rvec_final, _ = cv2.Rodrigues(r_final)

    line_correspondence = line_correspondence_summary(camera_features, lidar_features, assignment_names, final_stats)

    plot_line_correspondence(
        output_dir / "01_line_correspondence_camera_frame.png",
        camera_features,
        lidar_features,
        r_final,
        t_final,
        line_points,
        assignment_names,
        final_stats,
    )
    plot_camera_lidar_overlay(
        output_dir / "02_transformed_lidar_features_camera_frame.png",
        camera_features,
        lidar_features,
        r_final,
        t_final,
        board_points_sampled,
        line_points,
        assignment_names,
        args.max_plot_points,
    )
    image_overlay_written = plot_image_overlay(
        output_dir / "03_image_overlay_transformed_lidar_edges.png",
        dataset_dir / image_summary["image_path"].split("/")[-1],
        image_summary,
        r_final,
        t_final,
        board_points_sampled,
        line_points,
        assignment_names,
        args.max_image_overlay_points,
    )
    lidar_colored_points, lidar_colored_rgb = build_colored_lidar_cloud(
        board_points,
        line_points,
        assignment_names,
        max_board_points=args.max_colored_board_points,
    )
    write_colored_pcd(
        output_dir / "04_colored_lidar_features_lidar_frame.pcd",
        lidar_colored_points,
        lidar_colored_rgb,
    )
    camera_colored_points, camera_colored_rgb = build_colored_lidar_cloud(
        board_points,
        line_points,
        assignment_names,
        r=r_final,
        t=t_final,
        max_board_points=args.max_colored_board_points,
    )
    write_colored_pcd(
        output_dir / "05_colored_lidar_features_camera_frame.pcd",
        camera_colored_points,
        camera_colored_rgb,
    )
    rgb_colorized_summary = write_rgb_colorized_lidar_outputs(
        output_dir,
        dataset_dir,
        image_debug_dir,
        image_summary,
        r_final,
        t_final,
        args,
    )

    candidate_summaries = []
    for item in initial_candidates:
        candidate_summaries.append(
            {
                "assignment": item["assignment_names"],
                "corner_rms_m": item["corner_rms_m"],
                "point_to_plane_rms_m": item["point_to_plane_rms_m"],
                "mean_point_to_line_rms_m": item["mean_point_to_line_rms_m"],
                "length_error_sum_m": item["length_error_sum_m"],
                "axis_penalty": item["axis_penalty"],
                "axis_terms": item["axis_terms"],
                "data_score": item["data_score"],
                "total_score": item["total_score"],
            }
        )

    result = {
        "dataset_dir": str(dataset_dir),
        "convention": "X_camera = R_camera_lidar @ X_lidar + t_camera_lidar",
        "matching_contract": camera_features["matching_contract"],
        "selected_line_assignment_camera_to_lidar": assignment_names,
        "line_correspondence": line_correspondence,
        "initial_candidate_selection": {
            "selection_rule": "lowest total_score = data_score + 0.2 * plausible sensor-axis penalty",
            "kept_candidate_count": len(candidate_summaries),
            "candidates": candidate_summaries,
        },
        "extrinsic_camera_from_lidar": {
            "R": r_final.astype(float).tolist(),
            "t_m": t_final.astype(float).tolist(),
            "rvec_rodrigues": rvec_final.reshape(3).astype(float).tolist(),
            "T_4x4": matrix_to_list(r_final, t_final),
        },
        "extrinsic_lidar_from_camera": {
            "R": inv_r.astype(float).tolist(),
            "t_m": inv_t.astype(float).tolist(),
            "T_4x4": matrix_to_list(inv_r, inv_t),
        },
        "residuals_final": final_stats,
        "rgb_colorized_lidar_points": rgb_colorized_summary,
        "optimization": {
            "method": "numeric Gauss-Newton/LM on point-to-plane, point-to-line, and vector-alignment residuals",
            "iterations": len(optimization_history) - 1,
            "history": optimization_history,
            "weights": {
                "plane_weight": args.plane_weight,
                "line_weight": args.line_weight,
                "vector_weight": args.vector_weight,
            },
            "sample_counts": {
                "board_points": int(len(board_points_sampled)),
                "line_points": {name: int(len(points)) for name, points in line_points.items()},
            },
        },
        "output_files": [
            "01_line_correspondence_camera_frame.png",
            "02_transformed_lidar_features_camera_frame.png",
            "03_image_overlay_transformed_lidar_edges.png" if image_overlay_written else None,
            "04_colored_lidar_features_lidar_frame.pcd",
            "05_colored_lidar_features_camera_frame.pcd",
            "06_rgb_colored_lidar_points_lidar_frame.pcd" if rgb_colorized_summary and rgb_colorized_summary["valid_colored_points"] else None,
            "07_rgb_colored_lidar_points_camera_frame.pcd" if rgb_colorized_summary and rgb_colorized_summary["valid_colored_points"] else None,
            "08_rgb_colored_lidar_projection_on_image.png" if rgb_colorized_summary and rgb_colorized_summary["valid_colored_points"] else None,
            "extrinsic_result.json",
            "extrinsic_report.md",
        ],
    }
    result["output_files"] = [item for item in result["output_files"] if item is not None]
    (output_dir / "extrinsic_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(output_dir / "extrinsic_report.md", result)

    print(f"wrote: {output_dir}")
    print(f"assignment: {assignment_names}")
    print("R_camera_lidar:")
    print(r_final)
    print(f"t_camera_lidar_m: {t_final}")
    print(f"point_to_plane_rms_m: {final_stats['point_to_plane']['rms_m']:.6f}")
    print(
        "point_to_line_rms_m:",
        {side: round(stats["rms_m"], 6) for side, stats in final_stats["point_to_line"].items()},
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate LiDAR-to-camera extrinsic from fitted board plane and border lines")
    parser.add_argument("--dataset-dir", default="lidar_calib/lidar_calib_1")
    parser.add_argument("--image-debug-dir", default=None)
    parser.add_argument("--lidar-debug-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-board-points", type=int, default=6000)
    parser.add_argument("--max-line-points-per-line", type=int, default=800)
    parser.add_argument("--max-plot-points", type=int, default=12000)
    parser.add_argument("--max-image-overlay-points", type=int, default=5000)
    parser.add_argument("--max-colored-board-points", type=int, default=60000)
    parser.add_argument("--rgb-color-source-pcd", default="accumulated_cloud.pcd")
    parser.add_argument("--max-rgb-color-points", type=int, default=0)
    parser.add_argument("--max-rgb-projection-overlay-points", type=int, default=50000)
    parser.add_argument("--keep-candidate-count", type=int, default=8)
    parser.add_argument("--plane-weight", type=float, default=1.0)
    parser.add_argument("--line-weight", type=float, default=1.0)
    parser.add_argument("--vector-weight", type=float, default=2.0)
    parser.add_argument("--max-iterations", type=int, default=25)
    parser.add_argument("--lm-damping", type=float, default=1e-4)
    parser.add_argument("--numeric-jacobian-eps", type=float, default=1e-6)
    parser.add_argument("--convergence-step-norm", type=float, default=1e-9)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
