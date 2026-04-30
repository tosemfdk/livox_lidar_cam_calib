import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import numpy as np

from estimate_extrinsic import (
    CAMERA_SIDES,
    build_colored_lidar_cloud,
    inverse_transform,
    matrix_to_list,
    plot_camera_lidar_overlay,
    plot_image_overlay,
    plot_line_correspondence,
    read_json,
    read_xyz,
    sample_points,
    write_colored_pcd,
    write_rgb_colorized_lidar_outputs,
)
from estimate_joint_extrinsic import load_pose_item, make_montage


def transform_similarity(r, t, scale, points):
    return (scale * (r @ np.asarray(points, dtype=np.float64).T)).T + np.asarray(t, dtype=np.float64).reshape(1, 3)


def line_distance_vectors(points_camera, line):
    point = np.asarray(line["point_m"], dtype=np.float64)
    direction = np.asarray(line["direction_unit"], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    projection = np.eye(3, dtype=np.float64) - np.outer(direction, direction)
    return (projection @ (points_camera - point.reshape(1, 3)).T).T


def plane_signed_distances(points_camera, plane):
    normal = np.asarray(plane["normal_unit"], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    return points_camera @ normal + float(plane["d_m"])


def similarity_residual(params, pose_items, args):
    r, _ = cv2.Rodrigues(np.asarray(params[:3], dtype=np.float64))
    t = np.asarray(params[3:6], dtype=np.float64)
    scale = float(np.exp(params[6]))
    residuals = []

    for item in pose_items:
        board_camera = transform_similarity(r, t, scale, item["board_points"])
        plane_error = plane_signed_distances(board_camera, item["camera_features"]["plane"])
        residuals.append(args.plane_weight * plane_error / np.sqrt(max(len(plane_error), 1)))

        camera_lines = item["camera_features"]["outer_lines_camera"]
        for camera_side in CAMERA_SIDES:
            lidar_name = item["assignment_names"][camera_side]
            points_camera = transform_similarity(r, t, scale, item["line_points"][lidar_name])
            line_error = line_distance_vectors(points_camera, camera_lines[camera_side]).reshape(-1)
            residuals.append(args.line_weight * line_error / np.sqrt(max(len(points_camera), 1)))

    return np.concatenate(residuals)


def optimize_similarity(initial_r, initial_t, initial_scale, pose_items, args):
    rvec, _ = cv2.Rodrigues(initial_r)
    params = np.concatenate(
        [
            rvec.reshape(3),
            np.asarray(initial_t, dtype=np.float64).reshape(3),
            np.array([np.log(initial_scale)], dtype=np.float64),
        ]
    )
    damping = args.lm_damping
    eps = args.numeric_jacobian_eps

    current = similarity_residual(params, pose_items, args)
    current_cost = 0.5 * float(current @ current)
    history = [{"iteration": 0, "cost": current_cost, "rms": float(np.sqrt(np.mean(current**2))), "scale": float(np.exp(params[6]))}]

    for iteration in range(1, args.max_iterations + 1):
        jac = np.empty((len(current), 7), dtype=np.float64)
        for j in range(7):
            step = np.zeros(7, dtype=np.float64)
            step[j] = eps
            stepped = similarity_residual(params + step, pose_items, args)
            jac[:, j] = (stepped - current) / eps

        lhs = jac.T @ jac + damping * np.eye(7)
        rhs = -(jac.T @ current)
        try:
            delta = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

        accepted = False
        for _ in range(10):
            candidate_params = params + delta
            candidate = similarity_residual(candidate_params, pose_items, args)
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
                "scale": float(np.exp(params[6])),
            }
        )
        if np.linalg.norm(delta) < args.convergence_step_norm:
            break
        if not accepted and np.linalg.norm(delta) < args.convergence_step_norm * 10.0:
            break

    final_r, _ = cv2.Rodrigues(params[:3])
    return final_r, params[3:6], float(np.exp(params[6])), history


def similarity_residual_stats(r, t, scale, item):
    board_camera = transform_similarity(r, t, scale, item["board_points"])
    plane_dist = plane_signed_distances(board_camera, item["camera_features"]["plane"])

    line_stats = {}
    camera_lines = item["camera_features"]["outer_lines_camera"]
    for camera_side in CAMERA_SIDES:
        lidar_name = item["assignment_names"][camera_side]
        points_camera = transform_similarity(r, t, scale, item["line_points"][lidar_name])
        distances = np.linalg.norm(line_distance_vectors(points_camera, camera_lines[camera_side]), axis=1)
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
            "count": int(len(plane_dist)),
            "rms_m": float(np.sqrt(np.mean(plane_dist**2))),
            "median_abs_m": float(np.median(np.abs(plane_dist))),
            "p95_abs_m": float(np.percentile(np.abs(plane_dist), 95)),
            "max_abs_m": float(np.max(np.abs(plane_dist))),
        },
        "point_to_line": line_stats,
    }


def line_correspondence_summary(item, stats):
    lidar_by_name = {line["name"]: line for line in item["lidar_features"]["outer_line_features_lidar"]}
    summary = {}
    for side in CAMERA_SIDES:
        lidar_name = item["assignment_names"][side]
        camera_length = float(item["camera_features"]["outer_lines_camera"][side]["length_m"])
        lidar_length = float(lidar_by_name[lidar_name]["length_m"])
        summary[side] = {
            "camera_target_line": side,
            "lidar_fitted_line": lidar_name,
            "camera_length_m": camera_length,
            "lidar_length_m": lidar_length,
            "scaled_lidar_length_m": lidar_length * stats["scale"],
            "scaled_length_error_m": lidar_length * stats["scale"] - camera_length,
            "point_to_line_rms_m": stats["residuals"]["point_to_line"][side]["rms_m"],
            "point_to_line_p95_m": stats["residuals"]["point_to_line"][side]["p95_m"],
            "point_count": stats["residuals"]["point_to_line"][side]["count"],
        }
    return summary


def write_pose_visuals(item, output_dir, r, t, scale, stats, args):
    pose_dir = output_dir / item["dataset_dir"].name
    pose_dir.mkdir(parents=True, exist_ok=True)
    assignment = item["assignment_names"]
    scaled_r = scale * r

    plot_line_correspondence(
        pose_dir / "01_similarity_line_correspondence_camera_frame.png",
        item["camera_features"],
        item["lidar_features"],
        scaled_r,
        t,
        item["line_points"],
        assignment,
        stats["residuals"],
    )
    plot_camera_lidar_overlay(
        pose_dir / "02_similarity_transformed_lidar_features_camera_frame.png",
        item["camera_features"],
        item["lidar_features"],
        scaled_r,
        t,
        item["board_points"],
        item["line_points"],
        assignment,
        args.max_plot_points,
    )
    image_overlay_written = plot_image_overlay(
        pose_dir / "03_similarity_image_overlay_transformed_lidar_edges.png",
        item["dataset_dir"] / item["image_summary"]["image_path"].split("/")[-1],
        item["image_summary"],
        scaled_r,
        t,
        item["board_points"],
        item["line_points"],
        assignment,
        args.max_image_overlay_points,
    )

    lidar_colored_points, lidar_colored_rgb = build_colored_lidar_cloud(
        item["board_points"],
        item["line_points"],
        assignment,
        max_board_points=args.max_colored_board_points,
    )
    write_colored_pcd(
        pose_dir / "04_similarity_side_colored_lidar_features_lidar_frame.pcd",
        lidar_colored_points,
        lidar_colored_rgb,
    )
    camera_colored_points, camera_colored_rgb = build_colored_lidar_cloud(
        item["board_points"],
        item["line_points"],
        assignment,
        r=scaled_r,
        t=t,
        max_board_points=args.max_colored_board_points,
    )
    write_colored_pcd(
        pose_dir / "05_similarity_side_colored_lidar_features_camera_frame.pcd",
        camera_colored_points,
        camera_colored_rgb,
    )
    rgb_summary = write_rgb_colorized_lidar_outputs(
        pose_dir,
        item["dataset_dir"],
        item["image_debug_dir"],
        item["image_summary"],
        scaled_r,
        t,
        args,
    )
    outputs = [
        "01_similarity_line_correspondence_camera_frame.png",
        "02_similarity_transformed_lidar_features_camera_frame.png",
        "03_similarity_image_overlay_transformed_lidar_edges.png" if image_overlay_written else None,
        "04_similarity_side_colored_lidar_features_lidar_frame.pcd",
        "05_similarity_side_colored_lidar_features_camera_frame.pcd",
    ]
    if rgb_summary and rgb_summary["valid_colored_points"]:
        outputs.extend(rgb_summary["files"])
    return {
        "visualization_dir": str(pose_dir),
        "outputs": [item for item in outputs if item is not None],
        "rgb_colorized_lidar_points": rgb_summary,
    }


def write_report(path, result):
    lines = []
    lines.append("# Joint Similarity Extrinsic Calibration Result")
    lines.append("")
    lines.append(f"Convention: `{result['convention']}`")
    lines.append(f"Datasets: `{', '.join(result['datasets'])}`")
    lines.append(f"Scale: `{result['similarity_camera_from_lidar']['scale']:.9f}`")
    lines.append("")
    lines.append("## Similarity Transform")
    lines.append("```text")
    for row in result["similarity_camera_from_lidar"]["R"]:
        lines.append(" ".join(f"{value: .9f}" for value in row))
    lines.append("```")
    t = result["similarity_camera_from_lidar"]["t_m"]
    lines.append(f"t_camera_lidar_m: `[{t[0]:.9f}, {t[1]:.9f}, {t[2]:.9f}]`")
    lines.append("")
    lines.append("## Per-Dataset Residuals")
    for name, item in result["per_dataset"].items():
        plane = item["residuals"]["point_to_plane"]
        line_mean = np.mean([line["rms_m"] for line in item["residuals"]["point_to_line"].values()])
        lines.append(
            f"- `{name}`: plane RMS {plane['rms_m'] * 1000:.2f} mm, "
            f"mean line RMS {line_mean * 1000:.2f} mm"
        )
    lines.append("")
    lines.append("## Outputs")
    for output in result["output_files"]:
        lines.append(f"- `{output}`")
    for name, item in result["per_dataset"].items():
        lines.append(f"- `{name}` visuals: `{item['visualization']['visualization_dir']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_items = [load_pose_item(path, args) for path in args.dataset_dirs]
    rigid = read_json(args.initial_rigid_result)
    initial_r = np.asarray(rigid["extrinsic_camera_from_lidar"]["R"], dtype=np.float64)
    initial_t = np.asarray(rigid["extrinsic_camera_from_lidar"]["t_m"], dtype=np.float64)

    final_r, final_t, final_scale, history = optimize_similarity(initial_r, initial_t, 1.0, pose_items, args)
    inv_r, inv_t = inverse_transform(final_r, final_t / final_scale)
    rvec_final, _ = cv2.Rodrigues(final_r)

    per_dataset = {}
    for item in pose_items:
        residuals = similarity_residual_stats(final_r, final_t, final_scale, item)
        stats = {"residuals": residuals, "scale": final_scale}
        visuals = write_pose_visuals(item, output_dir, final_r, final_t, final_scale, stats, args)
        name = item["dataset_dir"].name
        per_dataset[name] = {
            "dataset_dir": str(item["dataset_dir"]),
            "line_assignment_camera_to_lidar": item["assignment_names"],
            "line_correspondence": line_correspondence_summary(item, stats),
            "residuals": residuals,
            "visualization": visuals,
        }

    dataset_names = [item["dataset_dir"].name for item in pose_items]
    line_montage = make_montage(
        output_dir,
        dataset_names,
        "01_similarity_line_correspondence_camera_frame.png",
        "00_similarity_line_correspondence_montage.png",
        (640, 360),
    )
    rgb_montage = make_montage(
        output_dir,
        dataset_names,
        "08_rgb_colored_lidar_projection_on_image.png",
        "00_similarity_rgb_projection_montage.png",
        (640, 360),
    )
    output_files = [
        item
        for item in [
            line_montage,
            rgb_montage,
            "joint_similarity_result.json",
            "joint_similarity_report.md",
        ]
        if item is not None
    ]

    result = {
        "datasets": dataset_names,
        "convention": "X_camera = scale * R_camera_lidar @ X_lidar + t_camera_lidar",
        "residual_design": {
            "parameters": "[rx, ry, rz, tx, ty, tz, log_scale]",
            "point_to_plane": "weight / sqrt(N_i) * (n_c^T * (s R P_l + t) + d_c)",
            "point_to_line": "weight / sqrt(K_ij) * (I - d_c d_c^T) * (s R Q_l + t - P_line_c)",
            "direction_residuals_in_lm": False,
        },
        "initialization": {
            "source": str(args.initial_rigid_result),
            "scale_initial": 1.0,
            "R_initial": initial_r.astype(float).tolist(),
            "t_initial_m": initial_t.astype(float).tolist(),
        },
        "similarity_camera_from_lidar": {
            "scale": final_scale,
            "R": final_r.astype(float).tolist(),
            "t_m": final_t.astype(float).tolist(),
            "rvec_rodrigues": rvec_final.reshape(3).astype(float).tolist(),
            "sR": (final_scale * final_r).astype(float).tolist(),
            "T_4x4_with_sR": matrix_to_list(final_scale * final_r, final_t),
        },
        "inverse_note": "For X_camera = s R X_lidar + t, inverse is X_lidar = (1/s) R^T (X_camera - t).",
        "similarity_lidar_from_camera": {
            "scale": float(1.0 / final_scale),
            "R": inv_r.astype(float).tolist(),
            "t_m": inv_t.astype(float).tolist(),
        },
        "optimization": {
            "method": "joint numeric Gauss-Newton/LM over normalized point-to-plane and point-to-line residuals",
            "iterations": len(history) - 1,
            "history": history,
            "weights": {
                "plane_weight": args.plane_weight,
                "line_weight": args.line_weight,
            },
            "sample_counts": {
                item["dataset_dir"].name: {
                    "board_points": int(len(item["board_points"])),
                    "line_points": {name: int(len(points)) for name, points in item["line_points"].items()},
                }
                for item in pose_items
            },
        },
        "per_dataset": per_dataset,
        "output_files": output_files,
    }
    (output_dir / "joint_similarity_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(output_dir / "joint_similarity_report.md", result)

    print(f"wrote: {output_dir}")
    print(f"scale: {final_scale:.9f}")
    print("R_camera_lidar:")
    print(final_r)
    print(f"t_camera_lidar_m: {final_t}")
    for name, item in per_dataset.items():
        plane_rms = item["residuals"]["point_to_plane"]["rms_m"]
        line_rms = {side: stats["rms_m"] for side, stats in item["residuals"]["point_to_line"].items()}
        print(f"{name}: plane_rms={plane_rms:.6f}, line_rms={line_rms}")


def parse_args():
    parser = argparse.ArgumentParser(description="Joint 7DoF similarity LiDAR-camera optimization over multiple board poses")
    parser.add_argument(
        "--dataset-dirs",
        nargs="+",
        default=[
            "lidar_calib/lidar_calib_1",
            "lidar_calib/lidar_calib_3",
            "lidar_calib/lidar_calib_6",
            "lidar_calib/lidar_calib_9",
        ],
    )
    parser.add_argument("--initial-rigid-result", default="lidar_calib/joint_extrinsic_debug_1_3_6_9/joint_extrinsic_result.json")
    parser.add_argument("--output-dir", default="lidar_calib/joint_similarity_debug_1_3_6_9")
    parser.add_argument("--max-board-points-per-dataset", type=int, default=6000)
    parser.add_argument("--max-line-points-per-line", type=int, default=800)
    parser.add_argument("--max-plot-points", type=int, default=12000)
    parser.add_argument("--max-image-overlay-points", type=int, default=5000)
    parser.add_argument("--max-colored-board-points", type=int, default=60000)
    parser.add_argument("--rgb-color-source-pcd", default="accumulated_cloud.pcd")
    parser.add_argument("--max-rgb-color-points", type=int, default=0)
    parser.add_argument("--max-rgb-projection-overlay-points", type=int, default=50000)
    parser.add_argument("--plane-weight", type=float, default=1.0)
    parser.add_argument("--line-weight", type=float, default=1.0)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--lm-damping", type=float, default=1e-4)
    parser.add_argument("--numeric-jacobian-eps", type=float, default=1e-6)
    parser.add_argument("--convergence-step-norm", type=float, default=1e-9)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
