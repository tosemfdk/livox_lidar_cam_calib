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
    residual_stats,
    residual_vector,
    sample_points,
    write_colored_pcd,
    write_rgb_colorized_lidar_outputs,
)


def average_rotations(rotations):
    merged = np.sum(rotations, axis=0)
    u, _, vt = np.linalg.svd(merged)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def load_pose_item(dataset_dir, args):
    dataset_dir = Path(dataset_dir)
    image_debug_dir = dataset_dir / "image_processing_debug"
    lidar_debug_dir = dataset_dir / "plane_filter_debug_sigma3"
    extrinsic_dir = dataset_dir / "extrinsic_debug"

    camera_features = read_json(image_debug_dir / "camera_features_for_calibration.json")
    lidar_features = read_json(lidar_debug_dir / "lidar_features_for_calibration.json")
    image_summary = read_json(image_debug_dir / "summary.json")
    single_result = read_json(extrinsic_dir / "extrinsic_result.json")

    board_points = read_xyz(lidar_debug_dir / lidar_features["plane"]["board_normal_band_pcd"])
    board_points = sample_points(board_points, args.max_board_points_per_dataset, 1000 + int(dataset_dir.name.split("_")[-1]))

    line_points = {}
    for line in lidar_features["outer_line_features_lidar"]:
        line_points[line["name"]] = sample_points(
            read_xyz(lidar_debug_dir / line["edge_inlier_pcd"]),
            args.max_line_points_per_line,
            2000 + len(line_points) + int(dataset_dir.name.split("_")[-1]),
        )

    return {
        "dataset_dir": dataset_dir,
        "image_debug_dir": image_debug_dir,
        "lidar_debug_dir": lidar_debug_dir,
        "camera_features": camera_features,
        "lidar_features": lidar_features,
        "image_summary": image_summary,
        "assignment_names": single_result["selected_line_assignment_camera_to_lidar"],
        "board_points": board_points,
        "line_points": line_points,
        "single_result": single_result,
    }


def joint_residual(params, pose_items, args):
    residuals = []
    for item in pose_items:
        residuals.append(
            residual_vector(
                params,
                item["camera_features"],
                item["lidar_features"],
                item["board_points"],
                item["line_points"],
                item["assignment_names"],
                args.plane_weight,
                args.line_weight,
                args.vector_weight,
            )
        )
    return np.concatenate(residuals)


def optimize_joint(initial_r, initial_t, pose_items, args):
    rvec, _ = cv2.Rodrigues(initial_r)
    params = np.concatenate([rvec.reshape(3), np.asarray(initial_t, dtype=np.float64).reshape(3)])
    damping = args.lm_damping
    eps = args.numeric_jacobian_eps

    current = joint_residual(params, pose_items, args)
    current_cost = 0.5 * float(current @ current)
    history = [{"iteration": 0, "cost": current_cost, "rms": float(np.sqrt(np.mean(current**2)))}]

    for iteration in range(1, args.max_iterations + 1):
        jac = np.empty((len(current), 6), dtype=np.float64)
        for j in range(6):
            step = np.zeros(6, dtype=np.float64)
            step[j] = eps
            stepped = joint_residual(params + step, pose_items, args)
            jac[:, j] = (stepped - current) / eps

        lhs = jac.T @ jac + damping * np.eye(6)
        rhs = -(jac.T @ current)
        try:
            delta = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]

        accepted = False
        for _ in range(10):
            candidate_params = params + delta
            candidate = joint_residual(candidate_params, pose_items, args)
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


def line_correspondence_summary(item, final_stats):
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
            "length_error_m": float(lidar_length - camera_length),
            "point_to_line_rms_m": final_stats["point_to_line"][side]["rms_m"],
            "point_to_line_p95_m": final_stats["point_to_line"][side]["p95_m"],
            "point_count": final_stats["point_to_line"][side]["count"],
        }
    return summary


def write_pose_visuals(item, output_dir, r, t, stats, args):
    pose_dir = output_dir / item["dataset_dir"].name
    pose_dir.mkdir(parents=True, exist_ok=True)
    assignment = item["assignment_names"]

    plot_line_correspondence(
        pose_dir / "01_joint_line_correspondence_camera_frame.png",
        item["camera_features"],
        item["lidar_features"],
        r,
        t,
        item["line_points"],
        assignment,
        stats,
    )
    plot_camera_lidar_overlay(
        pose_dir / "02_joint_transformed_lidar_features_camera_frame.png",
        item["camera_features"],
        item["lidar_features"],
        r,
        t,
        item["board_points"],
        item["line_points"],
        assignment,
        args.max_plot_points,
    )
    image_overlay_written = plot_image_overlay(
        pose_dir / "03_joint_image_overlay_transformed_lidar_edges.png",
        item["dataset_dir"] / item["image_summary"]["image_path"].split("/")[-1],
        item["image_summary"],
        r,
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
        pose_dir / "04_joint_side_colored_lidar_features_lidar_frame.pcd",
        lidar_colored_points,
        lidar_colored_rgb,
    )
    camera_colored_points, camera_colored_rgb = build_colored_lidar_cloud(
        item["board_points"],
        item["line_points"],
        assignment,
        r=r,
        t=t,
        max_board_points=args.max_colored_board_points,
    )
    write_colored_pcd(
        pose_dir / "05_joint_side_colored_lidar_features_camera_frame.pcd",
        camera_colored_points,
        camera_colored_rgb,
    )
    rgb_summary = write_rgb_colorized_lidar_outputs(
        pose_dir,
        item["dataset_dir"],
        item["image_debug_dir"],
        item["image_summary"],
        r,
        t,
        args,
    )

    outputs = [
        "01_joint_line_correspondence_camera_frame.png",
        "02_joint_transformed_lidar_features_camera_frame.png",
        "03_joint_image_overlay_transformed_lidar_edges.png" if image_overlay_written else None,
        "04_joint_side_colored_lidar_features_lidar_frame.pcd",
        "05_joint_side_colored_lidar_features_camera_frame.pcd",
    ]
    if rgb_summary and rgb_summary["valid_colored_points"]:
        outputs.extend(rgb_summary["files"])
    return {
        "visualization_dir": str(pose_dir),
        "outputs": [item for item in outputs if item is not None],
        "rgb_colorized_lidar_points": rgb_summary,
    }


def make_montage(output_dir, dataset_names, source_name, output_name, tile_size):
    images = []
    for dataset_name in dataset_names:
        path = output_dir / dataset_name / source_name
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.resize(image, tile_size, interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (260, 38), (255, 255, 255), -1)
        cv2.putText(
            image,
            dataset_name,
            (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        images.append(image)
    if not images:
        return None
    if len(images) == 1:
        montage = images[0]
    else:
        while len(images) % 2 != 0:
            images.append(np.zeros_like(images[-1]))
        rows = [np.hstack(images[i : i + 2]) for i in range(0, len(images), 2)]
        montage = np.vstack(rows)
    output_path = output_dir / output_name
    cv2.imwrite(str(output_path), montage)
    return output_path.name


def write_report(path, result):
    lines = []
    lines.append("# Joint Extrinsic Calibration Result")
    lines.append("")
    lines.append(f"Convention: `{result['convention']}`")
    lines.append(f"Datasets: `{', '.join(result['datasets'])}`")
    lines.append("")
    lines.append("## Joint Extrinsic")
    lines.append("```text")
    for row in result["extrinsic_camera_from_lidar"]["R"]:
        lines.append(" ".join(f"{value: .9f}" for value in row))
    lines.append("```")
    t = result["extrinsic_camera_from_lidar"]["t_m"]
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
    initial_rotations = [
        np.asarray(item["single_result"]["extrinsic_camera_from_lidar"]["R"], dtype=np.float64)
        for item in pose_items
    ]
    initial_translations = [
        np.asarray(item["single_result"]["extrinsic_camera_from_lidar"]["t_m"], dtype=np.float64)
        for item in pose_items
    ]
    initial_r = average_rotations(initial_rotations)
    initial_t = np.mean(initial_translations, axis=0)

    final_r, final_t, history = optimize_joint(initial_r, initial_t, pose_items, args)
    params_final = np.concatenate([cv2.Rodrigues(final_r)[0].reshape(3), final_t])
    inv_r, inv_t = inverse_transform(final_r, final_t)
    rvec_final, _ = cv2.Rodrigues(final_r)

    per_dataset = {}
    for item in pose_items:
        stats = residual_stats(
            params_final,
            item["camera_features"],
            item["lidar_features"],
            item["board_points"],
            item["line_points"],
            item["assignment_names"],
        )
        visuals = write_pose_visuals(item, output_dir, final_r, final_t, stats, args)
        name = item["dataset_dir"].name
        per_dataset[name] = {
            "dataset_dir": str(item["dataset_dir"]),
            "line_assignment_camera_to_lidar": item["assignment_names"],
            "line_correspondence": line_correspondence_summary(item, stats),
            "residuals": stats,
            "visualization": visuals,
        }

    dataset_names = [item["dataset_dir"].name for item in pose_items]
    line_montage = make_montage(
        output_dir,
        dataset_names,
        "01_joint_line_correspondence_camera_frame.png",
        "00_joint_line_correspondence_montage.png",
        (640, 360),
    )
    rgb_montage = make_montage(
        output_dir,
        dataset_names,
        "08_rgb_colored_lidar_projection_on_image.png",
        "00_joint_rgb_projection_montage.png",
        (640, 360),
    )
    output_files = [
        item
        for item in [
            line_montage,
            rgb_montage,
            "joint_extrinsic_result.json",
            "joint_extrinsic_report.md",
        ]
        if item is not None
    ]

    result = {
        "datasets": [Path(path).name for path in args.dataset_dirs],
        "convention": "X_camera = R_camera_lidar @ X_lidar + t_camera_lidar",
        "initialization": {
            "source": "mean of per-dataset single-pose extrinsics",
            "R_initial": initial_r.astype(float).tolist(),
            "t_initial_m": initial_t.astype(float).tolist(),
        },
        "extrinsic_camera_from_lidar": {
            "R": final_r.astype(float).tolist(),
            "t_m": final_t.astype(float).tolist(),
            "rvec_rodrigues": rvec_final.reshape(3).astype(float).tolist(),
            "T_4x4": matrix_to_list(final_r, final_t),
        },
        "extrinsic_lidar_from_camera": {
            "R": inv_r.astype(float).tolist(),
            "t_m": inv_t.astype(float).tolist(),
            "T_4x4": matrix_to_list(inv_r, inv_t),
        },
        "optimization": {
            "method": "joint numeric Gauss-Newton/LM over all dataset point-to-plane, point-to-line, and vector-alignment residuals",
            "iterations": len(history) - 1,
            "history": history,
            "weights": {
                "plane_weight": args.plane_weight,
                "line_weight": args.line_weight,
                "vector_weight": args.vector_weight,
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
    (output_dir / "joint_extrinsic_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_report(output_dir / "joint_extrinsic_report.md", result)

    print(f"wrote: {output_dir}")
    print("R_camera_lidar:")
    print(final_r)
    print(f"t_camera_lidar_m: {final_t}")
    for name, item in per_dataset.items():
        plane_rms = item["residuals"]["point_to_plane"]["rms_m"]
        line_rms = {side: stats["rms_m"] for side, stats in item["residuals"]["point_to_line"].items()}
        print(f"{name}: plane_rms={plane_rms:.6f}, line_rms={line_rms}")


def parse_args():
    parser = argparse.ArgumentParser(description="Joint LiDAR-camera extrinsic optimization over multiple board poses")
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
    parser.add_argument("--output-dir", default="lidar_calib/joint_extrinsic_debug_1_3_6_9")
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
    parser.add_argument("--vector-weight", type=float, default=2.0)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--lm-damping", type=float, default=1e-4)
    parser.add_argument("--numeric-jacobian-eps", type=float, default=1e-6)
    parser.add_argument("--convergence-step-norm", type=float, default=1e-9)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
