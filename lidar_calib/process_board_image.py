import argparse
import json
from pathlib import Path

import cv2
import numpy as np


SIDE_COLORS = {
    "top": (0, 180, 255),
    "right": (0, 255, 0),
    "bottom": (255, 120, 0),
    "left": (255, 0, 255),
}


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


def make_object_points(pattern_size, square_size):
    cols, rows = pattern_size
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] *= square_size
    return obj


def board_rectangles(board_squares, square_size, border_size):
    squares_x, squares_y = board_squares

    grid = np.array(
        [
            [-square_size, -square_size, 0.0],
            [(squares_x - 1) * square_size, -square_size, 0.0],
            [(squares_x - 1) * square_size, (squares_y - 1) * square_size, 0.0],
            [-square_size, (squares_y - 1) * square_size, 0.0],
        ],
        dtype=np.float32,
    )
    outer = np.array(
        [
            [-square_size - border_size, -square_size - border_size, 0.0],
            [(squares_x - 1) * square_size + border_size, -square_size - border_size, 0.0],
            [
                (squares_x - 1) * square_size + border_size,
                (squares_y - 1) * square_size + border_size,
                0.0,
            ],
            [-square_size - border_size, (squares_y - 1) * square_size + border_size, 0.0],
        ],
        dtype=np.float32,
    )
    return grid, outer


def project_points(points_3d, rvec, tvec, camera_matrix):
    projected, _ = cv2.projectPoints(points_3d, rvec, tvec, camera_matrix, np.zeros((5, 1)))
    return projected.reshape(-1, 2)


def transform_points(points_3d, rotation, translation):
    points_3d = np.asarray(points_3d, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).reshape(1, 3)
    return (rotation @ points_3d.T).T + translation


def line_feature_from_endpoints(name, endpoints_3d):
    endpoints_3d = np.asarray(endpoints_3d, dtype=np.float64)
    delta = endpoints_3d[1] - endpoints_3d[0]
    length = float(np.linalg.norm(delta))
    if length < 1e-12:
        raise ValueError(f"Degenerate camera line endpoint pair: {name}")
    direction = delta / length
    return {
        "name": name,
        "point_m": endpoints_3d[0].astype(float).tolist(),
        "direction_unit": direction.astype(float).tolist(),
        "endpoints_m": endpoints_3d.astype(float).tolist(),
        "length_m": length,
        "target_role": "camera_line_target_for_lidar_edge_point_to_line_residual",
    }


def draw_polyline(image, points, color, thickness=2):
    pts = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], True, color, thickness, cv2.LINE_AA)


def draw_label(image, text, origin, color=(255, 255, 255)):
    x, y = int(origin[0]), int(origin[1])
    cv2.putText(image, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def line_coeff_from_fit(vx, vy, x0, y0):
    direction = np.array([vx, vy], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]], dtype=np.float64)
    c = -float(normal.dot(np.array([x0, y0], dtype=np.float64)))
    return np.array([normal[0], normal[1], c], dtype=np.float64)


def intersect_lines(line_a, line_b):
    a1, b1, c1 = line_a
    a2, b2, c2 = line_b
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float64)


def fit_side_line(edge_xy, start, end, band_px, along_margin_px):
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    vector = end - start
    length = np.linalg.norm(vector)
    if length < 1.0:
        raise ValueError("Projected side is too short to fit")

    unit = vector / length
    normal = np.array([-unit[1], unit[0]], dtype=np.float64)
    rel = edge_xy - start
    along = rel @ unit
    dist = rel @ normal
    mask = (
        (along >= -along_margin_px)
        & (along <= length + along_margin_px)
        & (np.abs(dist) <= band_px)
    )
    selected = edge_xy[mask]

    if len(selected) < 20:
        return None, selected

    points = selected.astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
    if np.dot(np.array([vx, vy], dtype=np.float64), unit) < 0:
        vx, vy = -vx, -vy
    line = line_coeff_from_fit(float(vx), float(vy), float(x0), float(y0))
    return line, selected


def draw_full_line(image, line, color, thickness=2):
    h, w = image.shape[:2]
    a, b, c = line
    points = []

    if abs(b) > 1e-9:
        y0 = -(a * 0 + c) / b
        yw = -(a * (w - 1) + c) / b
        points.extend([(0, y0), (w - 1, yw)])
    if abs(a) > 1e-9:
        x0 = -(b * 0 + c) / a
        xh = -(b * (h - 1) + c) / a
        points.extend([(x0, 0), (xh, h - 1)])

    visible = []
    for x, y in points:
        if -w <= x <= 2 * w and -h <= y <= 2 * h:
            visible.append((int(round(x)), int(round(y))))

    if len(visible) >= 2:
        cv2.line(image, visible[0], visible[1], color, thickness, cv2.LINE_AA)


def draw_segment(image, point_a, point_b, color, thickness=2):
    a = tuple(np.round(point_a).astype(np.int32))
    b = tuple(np.round(point_b).astype(np.int32))
    cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


def draw_cross(image, point, color, size=8, thickness=2):
    x, y = np.round(point).astype(np.int32)
    cv2.line(image, (x - size, y), (x + size, y), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x, y - size), (x, y + size), color, thickness, cv2.LINE_AA)


def summarize_edge_fit(corner_offsets, threshold_px):
    if len(corner_offsets) != 4:
        return {
            "status": "diagnostic_only_incomplete_edge_fit",
            "max_corner_offset_px": None,
            "mean_corner_offset_px": None,
            "reason": "At least one side line or corner intersection was not available.",
        }

    norms = {name: values["norm_px"] for name, values in corner_offsets.items()}
    max_name = max(norms, key=norms.get)
    max_offset = norms[max_name]
    mean_offset = float(sum(norms.values()) / len(norms))
    if max_offset <= threshold_px:
        status = "diagnostic_only_consistent_with_projection"
        reason = (
            "Canny-fit line intersections stay within the configured projection-offset threshold; "
            "the accepted camera border still comes from PnP plus known board geometry."
        )
    else:
        status = "diagnostic_only_rejected_as_camera_border"
        reason = (
            f"The largest fitted-line corner offset is {max_offset:.2f}px at {max_name}, "
            "so edge-fit output is kept as a diagnostic instead of the camera border."
        )

    return {
        "status": status,
        "max_corner_offset_px": float(max_offset),
        "max_corner_offset_name": max_name,
        "mean_corner_offset_px": mean_offset,
        "threshold_px": float(threshold_px),
        "reason": reason,
    }


def find_board_pose(gray, pattern_size, object_points, camera_matrix):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ok:
        raise RuntimeError(f"Chessboard corners not found for pattern {pattern_size}")

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        refined,
        camera_matrix,
        np.zeros((5, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("solvePnP failed")

    projected = project_points(object_points, rvec, tvec, camera_matrix)
    observed = refined.reshape(-1, 2)
    reprojection_rms = float(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=1))))
    return refined, rvec, tvec, reprojection_rms


def run(args):
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir) if args.output_dir else dataset_dir / "image_processing_debug"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_path = dataset_dir / args.image_name
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not open image: {image_path}")

    camera_matrix, distortion, intrinsic_size = load_intrinsics(Path(args.intrinsic))
    image_h, image_w = image.shape[:2]
    if intrinsic_size != (image_w, image_h):
        raise ValueError(f"Intrinsic size {intrinsic_size} does not match image size {(image_w, image_h)}")

    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        distortion,
        (image_w, image_h),
        args.undistort_alpha,
        (image_w, image_h),
    )
    undistorted = cv2.undistort(image, camera_matrix, distortion, None, new_camera_matrix)
    gray = cv2.cvtColor(undistorted, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(str(output_dir / "00_original.png"), image)
    cv2.imwrite(str(output_dir / "01_undistorted.png"), undistorted)

    board_squares = (args.board_squares_x, args.board_squares_y)
    pattern_size = (board_squares[0] - 1, board_squares[1] - 1)
    object_points = make_object_points(pattern_size, args.square_size_m)
    corners, rvec, tvec, reprojection_rms = find_board_pose(
        gray,
        pattern_size,
        object_points,
        new_camera_matrix,
    )

    corner_vis = undistorted.copy()
    cv2.drawChessboardCorners(corner_vis, pattern_size, corners, True)
    draw_label(corner_vis, f"pattern {pattern_size[0]}x{pattern_size[1]}, RMS {reprojection_rms:.3f}px", (12, 28))
    cv2.imwrite(str(output_dir / "02_chessboard_corners.png"), corner_vis)

    grid_3d, outer_3d = board_rectangles(board_squares, args.square_size_m, args.border_size_m)
    grid_uv = project_points(grid_3d, rvec, tvec, new_camera_matrix)
    outer_uv = project_points(outer_3d, rvec, tvec, new_camera_matrix)

    pose_vis = undistorted.copy()
    draw_polyline(pose_vis, grid_uv, (0, 255, 255), 1)
    draw_polyline(pose_vis, outer_uv, (255, 0, 255), 1)
    cv2.drawFrameAxes(
        pose_vis,
        new_camera_matrix,
        np.zeros((5, 1)),
        rvec,
        tvec,
        args.axis_length_m,
        1,
    )
    draw_label(pose_vis, "yellow: checker area, magenta: outer white-border boundary", (12, 28))
    cv2.imwrite(str(output_dir / "03_board_plane_projection.png"), pose_vis)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, args.canny_low, args.canny_high)
    cv2.imwrite(str(output_dir / "04_canny_edges.png"), edges)

    hough_vis = undistorted.copy()
    hough = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=args.hough_threshold,
        minLineLength=args.hough_min_length,
        maxLineGap=args.hough_max_gap,
    )
    hough_count = 0
    if hough is not None:
        hough_count = len(hough)
        for line in hough[:, 0, :]:
            x1, y1, x2, y2 = [int(v) for v in line]
            cv2.line(hough_vis, (x1, y1), (x2, y2), (150, 150, 150), 1, cv2.LINE_AA)
    draw_polyline(hough_vis, outer_uv, (255, 0, 255), 2)
    draw_label(hough_vis, f"Hough diagnostic only: {hough_count} candidates, not used for calibration", (12, 28))
    cv2.imwrite(str(output_dir / "05_hough_candidates_with_outer_prior.png"), hough_vis)

    edge_yx = np.column_stack(np.nonzero(edges))
    edge_xy = edge_yx[:, ::-1].astype(np.float64)
    sides = {
        "top": (outer_uv[0], outer_uv[1]),
        "right": (outer_uv[1], outer_uv[2]),
        "bottom": (outer_uv[3], outer_uv[2]),
        "left": (outer_uv[0], outer_uv[3]),
    }

    selected_vis = undistorted.copy()
    fitted_lines = {}
    selected_counts = {}
    selected_points = {}
    for name, (start, end) in sides.items():
        line, selected = fit_side_line(edge_xy, start, end, args.edge_band_px, args.along_margin_px)
        selected_counts[name] = int(len(selected))
        selected_points[name] = selected
        color = SIDE_COLORS[name]
        for x, y in np.round(selected).astype(np.int32):
            if 0 <= x < image_w and 0 <= y < image_h:
                selected_vis[y, x] = color
        if line is not None:
            fitted_lines[name] = line
        midpoint = (np.asarray(start) + np.asarray(end)) * 0.5
        draw_label(selected_vis, f"{name}: {len(selected)} px", midpoint, color)
    draw_polyline(selected_vis, outer_uv, (255, 255, 255), 1)
    draw_label(selected_vis, "Canny diagnostic candidates only; accepted border is projected geometry", (12, 28))
    cv2.imwrite(str(output_dir / "06_selected_outer_edge_pixels.png"), selected_vis)

    accepted_vis = undistorted.copy()
    draw_polyline(accepted_vis, outer_uv, (255, 0, 255), 1)
    for corner_name, point in {
        "top_left": outer_uv[0],
        "top_right": outer_uv[1],
        "bottom_right": outer_uv[2],
        "bottom_left": outer_uv[3],
    }.items():
        draw_cross(accepted_vis, point, (255, 255, 255), 5, 1)
        draw_label(accepted_vis, corner_name, point + np.array([6.0, -6.0]), (255, 255, 255))
    draw_label(accepted_vis, "accepted camera border: PnP + known board geometry", (12, 28))
    cv2.imwrite(str(output_dir / "07_camera_outer_border_projection.png"), accepted_vis)

    intersections = {}
    pairs = {
        "top_left": ("top", "left"),
        "top_right": ("top", "right"),
        "bottom_right": ("bottom", "right"),
        "bottom_left": ("bottom", "left"),
    }
    for corner_name, (a, b) in pairs.items():
        if a in fitted_lines and b in fitted_lines:
            point = intersect_lines(fitted_lines[a], fitted_lines[b])
            if point is not None:
                intersections[corner_name] = point

    fitted_vis = undistorted.copy()
    draw_polyline(fitted_vis, outer_uv, (255, 0, 255), 1)
    if len(intersections) == 4:
        draw_segment(fitted_vis, intersections["top_left"], intersections["top_right"], SIDE_COLORS["top"], 1)
        draw_segment(fitted_vis, intersections["top_right"], intersections["bottom_right"], SIDE_COLORS["right"], 1)
        draw_segment(fitted_vis, intersections["bottom_left"], intersections["bottom_right"], SIDE_COLORS["bottom"], 1)
        draw_segment(fitted_vis, intersections["top_left"], intersections["bottom_left"], SIDE_COLORS["left"], 1)
    else:
        for name, line in fitted_lines.items():
            draw_full_line(fitted_vis, line, SIDE_COLORS[name], 2)

    for corner_name, point in intersections.items():
        cv2.circle(fitted_vis, tuple(np.round(point).astype(np.int32)), 3, (0, 0, 255), -1, cv2.LINE_AA)
        draw_label(fitted_vis, corner_name, point + np.array([6.0, -6.0]), (0, 0, 255))

    draw_label(fitted_vis, "diagnostic only: edge-fit lines are not used for calibration", (12, 28))
    cv2.imwrite(str(output_dir / "08_edge_fit_vs_projection_diagnostic.png"), fitted_vis)

    projected_corners_by_name = {
        "top_left": outer_uv[0],
        "top_right": outer_uv[1],
        "bottom_right": outer_uv[2],
        "bottom_left": outer_uv[3],
    }
    corner_offsets = {}
    for name, point in intersections.items():
        projected = projected_corners_by_name[name]
        offset = point - projected
        corner_offsets[name] = {
            "dx_px": float(offset[0]),
            "dy_px": float(offset[1]),
            "norm_px": float(np.linalg.norm(offset)),
        }
    edge_fit_summary = summarize_edge_fit(corner_offsets, args.edge_fit_warning_threshold_px)

    if "top_right" in intersections:
        tr_debug = undistorted.copy()
        for side_name in ("top", "right"):
            color = SIDE_COLORS[side_name]
            for x, y in np.round(selected_points[side_name]).astype(np.int32):
                if 0 <= x < image_w and 0 <= y < image_h:
                    tr_debug[y, x] = color
        if len(intersections) == 4:
            draw_segment(tr_debug, intersections["top_left"], intersections["top_right"], SIDE_COLORS["top"], 1)
            draw_segment(tr_debug, intersections["top_right"], intersections["bottom_right"], SIDE_COLORS["right"], 1)
        draw_cross(tr_debug, projected_corners_by_name["top_right"], (255, 255, 255), 6, 1)
        cv2.circle(
            tr_debug,
            tuple(np.round(intersections["top_right"]).astype(np.int32)),
            3,
            (0, 0, 255),
            -1,
            cv2.LINE_AA,
        )
        offset = corner_offsets["top_right"]
        center = 0.5 * (projected_corners_by_name["top_right"] + intersections["top_right"])
        x0 = max(0, int(center[0] - 160))
        x1 = min(image_w, int(center[0] + 170))
        y0 = max(0, int(center[1] - 90))
        y1 = min(image_h, int(center[1] + 105))
        top_right_crop = tr_debug[y0:y1, x0:x1].copy()
        draw_label(top_right_crop, "white cross: projected prior", (8, 20))
        draw_label(top_right_crop, f"red: fitted top/right intersection, offset {offset['norm_px']:.1f}px", (8, 42), (0, 0, 255))
        cv2.imwrite(str(output_dir / "09_top_right_diagnostic.png"), top_right_crop)

    rotation, _ = cv2.Rodrigues(rvec)
    normal = rotation[:, 2].reshape(3)
    plane_d = -float(normal.dot(tvec.reshape(3)))
    if normal[2] < 0:
        normal = -normal
        plane_d = -plane_d

    outer_camera_3d = transform_points(outer_3d, rotation, tvec)
    camera_line_endpoint_pairs = {
        "top": np.vstack([outer_camera_3d[0], outer_camera_3d[1]]),
        "right": np.vstack([outer_camera_3d[1], outer_camera_3d[2]]),
        "bottom": np.vstack([outer_camera_3d[3], outer_camera_3d[2]]),
        "left": np.vstack([outer_camera_3d[0], outer_camera_3d[3]]),
    }
    camera_outer_lines = {
        name: line_feature_from_endpoints(name, endpoints)
        for name, endpoints in camera_line_endpoint_pairs.items()
    }
    expected_outer_size_m = {
        "width_top_bottom_m": float((board_squares[0] * args.square_size_m) + (2.0 * args.border_size_m)),
        "height_left_right_m": float((board_squares[1] * args.square_size_m) + (2.0 * args.border_size_m)),
    }
    matching_contract = {
        "answer_to_point_vs_line_question": (
            "Use LiDAR points against camera mathematical plane/line targets, plus vector alignment terms. "
            "This is not a LiDAR point-to-image-point or corner-to-corner matching pipeline."
        ),
        "camera_role": {
            "plane": "Target plane in camera coordinates from PnP and known checkerboard geometry.",
            "outer_lines": "Target 3D border lines in camera coordinates from PnP and known outer border geometry.",
        },
        "lidar_role_expected_next": {
            "board_plane_points": "After applying extrinsic T_camera_lidar, minimize point-to-camera-plane distances.",
            "edge_points_by_line": "After applying extrinsic T_camera_lidar, minimize point-to-corresponding-camera-line distances.",
            "line_directions": "Use fitted LiDAR line directions and camera line directions as rotation/vector consistency constraints or initialization evidence.",
        },
        "residual_types": [
            "point_to_plane: transformed LiDAR board points -> camera board plane",
            "point_to_line: transformed LiDAR edge points -> camera outer border lines",
            "vector_alignment: transformed LiDAR plane normal / line directions -> camera normal / line directions",
        ],
        "line_correspondence_note": (
            "Camera lines are named top/right/bottom/left from board geometry. "
            "LiDAR edge_line_N outputs are not guaranteed to use the same order; "
            "the next calibration stage must assign correspondences by length, direction, initial extrinsic, or permutation scoring."
        ),
        "not_used_as_primary_residual": [
            "point_to_point corner matching",
            "raw Canny/Hough image line fitting",
        ],
    }
    camera_features = {
        "coordinate_frame": "camera",
        "source": "process_board_image.py",
        "dataset_dir": str(dataset_dir),
        "image_path": str(image_path),
        "matching_contract": matching_contract,
        "board": {
            "squares_x": board_squares[0],
            "squares_y": board_squares[1],
            "square_size_m": args.square_size_m,
            "border_size_m": args.border_size_m,
            "expected_outer_size_m": expected_outer_size_m,
        },
        "plane": {
            "normal_unit": normal.astype(float).tolist(),
            "d_m": plane_d,
            "equation": "normal_unit dot X_camera + d_m = 0",
            "target_role": "camera_plane_target_for_lidar_point_to_plane_residual",
        },
        "outer_corners_camera_m": {
            "top_left": outer_camera_3d[0].astype(float).tolist(),
            "top_right": outer_camera_3d[1].astype(float).tolist(),
            "bottom_right": outer_camera_3d[2].astype(float).tolist(),
            "bottom_left": outer_camera_3d[3].astype(float).tolist(),
        },
        "outer_lines_camera": camera_outer_lines,
    }
    camera_feature_file = output_dir / "camera_features_for_calibration.json"
    camera_feature_file.write_text(json.dumps(camera_features, indent=2), encoding="utf-8")

    summary = {
        "dataset_dir": str(dataset_dir),
        "image_path": str(image_path),
        "intrinsic_path": str(args.intrinsic),
        "board": {
            "squares_x": board_squares[0],
            "squares_y": board_squares[1],
            "inner_corners_x": pattern_size[0],
            "inner_corners_y": pattern_size[1],
            "square_size_m": args.square_size_m,
            "border_size_m": args.border_size_m,
        },
        "camera_matrix_original": camera_matrix.tolist(),
        "distortion": distortion.reshape(-1).tolist(),
        "camera_matrix_undistorted": new_camera_matrix.tolist(),
        "rvec": rvec.reshape(-1).tolist(),
        "tvec_m": tvec.reshape(-1).tolist(),
        "plane_camera": {
            "normal_unit": normal.tolist(),
            "d_m": plane_d,
            "equation": "normal_unit dot X_camera + d_m = 0",
        },
        "calibration_matching_contract": matching_contract,
        "camera_feature_export": {
            "file": camera_feature_file.name,
            "coordinate_frame": "camera",
            "contains": [
                "camera board plane target",
                "camera outer border line targets",
                "point-to-plane / point-to-line matching contract",
            ],
        },
        "reprojection_rms_px": reprojection_rms,
        "projected_grid_corners_px": grid_uv.tolist(),
        "projected_outer_border_corners_px": outer_uv.tolist(),
        "camera_border_for_calibration": {
            "source": "pnp_known_board_geometry_projection",
            "uses_canny_or_hough": False,
            "corners_px": outer_uv.tolist(),
            "reason": (
                "The projected outer border is constrained by detected chessboard corners, "
                "known square size, known white-border width, and camera intrinsics. "
                "Canny/Hough line detections are more sensitive to background straight edges."
            ),
        },
        "selected_edge_pixel_counts": selected_counts,
        "canny_summary": {
            "status": "diagnostic_only_not_used_for_calibration",
            "edge_band_px": args.edge_band_px,
            "along_margin_px": args.along_margin_px,
        },
        "hough_summary": {
            "status": "diagnostic_only_not_used_for_calibration",
            "candidate_count": hough_count,
            "threshold": args.hough_threshold,
            "min_line_length": args.hough_min_length,
            "max_line_gap": args.hough_max_gap,
        },
        "fitted_lines_ax_by_c": {name: line.tolist() for name, line in fitted_lines.items()},
        "fitted_intersections_px": {name: point.tolist() for name, point in intersections.items()},
        "corner_offsets_from_projected_px": corner_offsets,
        "accepted_camera_outer_border_px": outer_uv.tolist(),
        "edge_fit_summary": edge_fit_summary,
        "output_files": [
            "00_original.png",
            "01_undistorted.png",
            "02_chessboard_corners.png",
            "03_board_plane_projection.png",
            "04_canny_edges.png",
            "05_hough_candidates_with_outer_prior.png",
            "06_selected_outer_edge_pixels.png",
            "07_camera_outer_border_projection.png",
            "08_edge_fit_vs_projection_diagnostic.png",
            "09_top_right_diagnostic.png",
            "camera_features_for_calibration.json",
            "summary.json",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"wrote: {output_dir}")
    print(f"reprojection_rms_px: {reprojection_rms:.4f}")
    print(f"plane_normal: {normal}")
    print(f"plane_d_m: {plane_d:.6f}")
    print(f"selected_edge_pixel_counts: {selected_counts}")


def parse_args():
    parser = argparse.ArgumentParser(description="Stepwise checkerboard image processing visualization")
    parser.add_argument("--dataset-dir", default="lidar_calib/lidar_calib_8")
    parser.add_argument("--image-name", default="calibration_image.png")
    parser.add_argument("--intrinsic", default="lidar_calib/realsense_intrinsic.yml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--board-squares-x", type=int, default=7)
    parser.add_argument("--board-squares-y", type=int, default=10)
    parser.add_argument("--square-size-m", type=float, default=0.10)
    parser.add_argument("--border-size-m", type=float, default=0.075)
    parser.add_argument("--undistort-alpha", type=float, default=0.0)
    parser.add_argument("--axis-length-m", type=float, default=0.25)
    parser.add_argument("--canny-low", type=int, default=40)
    parser.add_argument("--canny-high", type=int, default=120)
    parser.add_argument("--hough-threshold", type=int, default=45)
    parser.add_argument("--hough-min-length", type=int, default=45)
    parser.add_argument("--hough-max-gap", type=int, default=10)
    parser.add_argument("--edge-band-px", type=float, default=8.0)
    parser.add_argument("--along-margin-px", type=float, default=18.0)
    parser.add_argument("--edge-fit-warning-threshold-px", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
