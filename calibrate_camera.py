#!/usr/bin/env python
"""Calibrate a camera from chessboard or circle-grid images/video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: cv2. Install dependencies with:\n"
        "  python -m pip install -r requirements.txt"
    ) from exc


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def parse_pattern_size(value: str) -> tuple[int, int]:
    parts = value.lower().replace(",", "x").split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Pattern size must look like 9x6")
    cols, rows = int(parts[0]), int(parts[1])
    if cols <= 1 or rows <= 1:
        raise argparse.ArgumentTypeError("Pattern size must be at least 2x2")
    return cols, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate camera intrinsics from calibration target images/video."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Folder containing calibration images, a single image, or a video file.",
    )
    parser.add_argument(
        "--pattern-type",
        choices=[
            "chessboard",
            "symmetric-circles",
            "asymmetric-circles",
            "staggered-circles",
        ],
        default="symmetric-circles",
        help="Calibration target type.",
    )
    parser.add_argument(
        "--pattern-size",
        type=parse_pattern_size,
        default=(9, 6),
        help="Detected points as COLSxROWS. Defaults to 9x6.",
    )
    parser.add_argument(
        "--row-counts",
        default="5,4,5,4,5,4",
        help="For staggered-circles, comma-separated dot counts per row.",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        required=True,
        help="Grid spacing in meters.",
    )
    parser.add_argument("--output", type=Path, default=Path("camera_calibration.npz"))
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument("--enhanced-dir", type=Path)
    parser.add_argument("--detect-scale", type=float, default=2.0)
    parser.add_argument("--frame-step", type=int, default=30)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--enhance", action="store_true")
    parser.add_argument("--blur-threshold", type=float, default=0.0)
    parser.add_argument("--blob-min-area", type=float, default=20.0)
    parser.add_argument("--blob-max-area", type=float, default=50000.0)
    parser.add_argument("--blob-min-circularity", type=float, default=0.45)
    parser.add_argument("--blob-min-convexity", type=float, default=0.65)
    parser.add_argument("--blob-min-inertia", type=float, default=0.15)
    return parser.parse_args()


def iter_images(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Image folder does not exist: {folder}")
    return sorted(
        path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def iter_input_frames(input_path: Path, frame_step: int):
    if input_path.is_dir():
        for image_path in iter_images(input_path):
            image = cv2.imread(str(image_path))
            if image is not None:
                yield image_path.name, image
        return

    if input_path.suffix.lower() in IMAGE_EXTENSIONS:
        image = cv2.imread(str(input_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {input_path}")
        yield input_path.name, image
        return

    if input_path.suffix.lower() in VIDEO_EXTENSIONS:
        if frame_step <= 0:
            raise ValueError("--frame-step must be greater than 0")
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {input_path}")
        frame_index = 0
        yielded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_step == 0:
                yielded += 1
                yield f"frame_{frame_index:06d}.jpg", frame
            frame_index += 1
        capture.release()
        if yielded == 0:
            raise RuntimeError(f"No frames could be read from {input_path}")
        return

    raise ValueError("Input must be an image folder, image file, or video file")


def parse_row_counts(value: str) -> list[int]:
    counts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("--row-counts must contain positive integers")
    return counts


def sharpness_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def enhance_gray(gray: np.ndarray) -> np.ndarray:
    denoised = cv2.fastNlMeansDenoising(
        gray, None, h=7, templateWindowSize=7, searchWindowSize=21
    )
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    blurred = cv2.GaussianBlur(contrast, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(contrast, 1.8, blurred, -0.8, 0)


def make_object_points(
    pattern_type: str,
    pattern_size: tuple[int, int],
    spacing: float,
    row_counts: list[int] | None = None,
) -> np.ndarray:
    if pattern_type == "staggered-circles":
        if row_counts is None:
            raise ValueError("staggered-circles requires row counts")
        points = []
        for row, count in enumerate(row_counts):
            offset = 0.5 if row % 2 else 0.0
            for col in range(count):
                points.append((col + offset, row, 0.0))
        return np.asarray(points, dtype=np.float32) * spacing

    cols, rows = pattern_size
    object_points = np.zeros((rows * cols, 3), np.float32)
    if pattern_type in {"chessboard", "symmetric-circles"}:
        object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    else:
        points = []
        for row in range(rows):
            for col in range(cols):
                points.append((2 * col + row % 2, row))
        object_points[:, :2] = np.asarray(points, dtype=np.float32)
    object_points *= spacing
    return object_points


def make_blob_detector(args: argparse.Namespace):
    scale = args.detect_scale
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = args.blob_min_area * scale * scale
    params.maxArea = args.blob_max_area * scale * scale
    params.filterByColor = True
    params.blobColor = 0
    params.filterByCircularity = True
    params.minCircularity = args.blob_min_circularity
    params.filterByConvexity = True
    params.minConvexity = args.blob_min_convexity
    params.filterByInertia = True
    params.minInertiaRatio = args.blob_min_inertia
    return cv2.SimpleBlobDetector_create(params)


def scale_gray(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0:
        raise ValueError("--detect-scale must be greater than 0")
    if scale == 1.0:
        return gray
    return cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
    )


def find_standard_pattern(
    gray: np.ndarray,
    pattern_type: str,
    pattern_size: tuple[int, int],
    blob_detector,
    detect_scale: float,
) -> tuple[bool, np.ndarray | None]:
    detection_gray = scale_gray(gray, detect_scale)
    cols, rows = pattern_size

    if pattern_type == "chessboard":
        found, corners = cv2.findChessboardCorners(
            detection_gray,
            (cols, rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH
            + cv2.CALIB_CB_NORMALIZE_IMAGE
            + cv2.CALIB_CB_FAST_CHECK,
        )
        if not found:
            return False, corners
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        points = cv2.cornerSubPix(detection_gray, corners, (11, 11), (-1, -1), criteria)
    else:
        flags = cv2.CALIB_CB_SYMMETRIC_GRID
        if pattern_type == "asymmetric-circles":
            flags = cv2.CALIB_CB_ASYMMETRIC_GRID
        found, points = cv2.findCirclesGrid(
            detection_gray,
            (cols, rows),
            flags=flags | cv2.CALIB_CB_CLUSTERING,
            blobDetector=blob_detector,
        )

    if found and detect_scale != 1.0:
        points = points / detect_scale
    return found, points


def group_points_by_rows(points: np.ndarray, row_count: int) -> list[np.ndarray]:
    sorted_points = points[np.argsort(points[:, 1])]
    y_span = float(sorted_points[-1, 1] - sorted_points[0, 1])
    if y_span <= 0:
        return []
    row_tolerance = max(8.0, y_span / row_count * 0.35)
    rows: list[list[np.ndarray]] = []
    for point in sorted_points:
        row_y = np.mean([p[1] for p in rows[-1]]) if rows else None
        if row_y is None or abs(float(point[1] - row_y)) > row_tolerance:
            rows.append([point])
        else:
            rows[-1].append(point)
    return [np.asarray(sorted(row, key=lambda p: p[0]), dtype=np.float32) for row in rows]


def connected_point_components(points: np.ndarray) -> list[np.ndarray]:
    if len(points) <= 1:
        return [points] if len(points) else []
    distances = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
    nearest = np.partition(distances + np.eye(len(points)) * 1e9, 1, axis=1)[:, 1]
    threshold = float(np.percentile(nearest, 50) * 1.8)
    seen: set[int] = set()
    components: list[np.ndarray] = []
    for start in range(len(points)):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component_indices = []
        while stack:
            current = stack.pop()
            component_indices.append(current)
            for neighbor in np.where(distances[current] < threshold)[0]:
                neighbor = int(neighbor)
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(points[component_indices])
    return sorted(components, key=len, reverse=True)


def select_staggered_rows(
    rows: list[np.ndarray], row_counts: list[int]
) -> list[np.ndarray] | None:
    expected_rows = len(row_counts)
    if len(rows) < expected_rows:
        return None
    for start in range(len(rows) - expected_rows + 1):
        window = rows[start : start + expected_rows]
        if all(len(row) >= count for row, count in zip(window, row_counts)):
            selected = []
            for row_points, expected_count in zip(window, row_counts):
                if len(row_points) > expected_count:
                    center_x = float(np.median(row_points[:, 0]))
                    order = np.argsort(np.abs(row_points[:, 0] - center_x))
                    row_points = row_points[order[:expected_count]]
                    row_points = row_points[np.argsort(row_points[:, 0])]
                selected.append(row_points)
            return selected
    return None


def find_staggered_pattern(
    gray: np.ndarray,
    blob_detector,
    detect_scale: float,
    row_counts: list[int],
) -> tuple[bool, np.ndarray | None]:
    detection_gray = scale_gray(gray, detect_scale)
    keypoints = blob_detector.detect(detection_gray)
    if not keypoints:
        return False, None
    points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
    if detect_scale != 1.0:
        points = points / detect_scale

    for component in connected_point_components(points):
        if len(component) < sum(row_counts):
            continue
        rows = group_points_by_rows(component, len(row_counts))
        selected_rows = select_staggered_rows(rows, row_counts)
        if selected_rows is not None:
            ordered = np.concatenate(selected_rows, axis=0).reshape(-1, 1, 2)
            return True, ordered.astype(np.float32)
    return False, points.reshape(-1, 1, 2)


def draw_pattern_points(
    image: np.ndarray,
    pattern_type: str,
    pattern_size: tuple[int, int],
    points: np.ndarray | None,
    found: bool,
) -> np.ndarray:
    preview = image.copy()
    if pattern_type == "chessboard":
        cv2.drawChessboardCorners(preview, pattern_size, points, found)
    elif points is not None:
        color = (0, 255, 0) if found else (0, 0, 255)
        for point in points.reshape(-1, 2):
            cv2.circle(preview, tuple(np.round(point).astype(int)), 5, color, -1)
    return preview


def main() -> int:
    args = parse_args()
    if args.square_size <= 0:
        raise ValueError("--square-size must be greater than 0")

    row_counts = parse_row_counts(args.row_counts)
    object_template = make_object_points(
        args.pattern_type, args.pattern_size, args.square_size, row_counts
    )
    blob_detector = make_blob_detector(args)

    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    if args.enhanced_dir:
        args.enhanced_dir.mkdir(parents=True, exist_ok=True)

    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    detected_count = 0
    skipped_blurry = 0
    processed_count = 0

    for index, (frame_name, image) in enumerate(
        iter_input_frames(args.input, args.frame_step), start=1
    ):
        processed_count += 1
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raw_sharpness = sharpness_score(gray)
        if args.blur_threshold > 0 and raw_sharpness < args.blur_threshold:
            skipped_blurry += 1
            print(f"[{index}] blurry ({raw_sharpness:.1f}): {frame_name}")
            continue

        detection_gray = enhance_gray(gray) if args.enhance else gray
        if args.enhanced_dir:
            cv2.imwrite(str(args.enhanced_dir / frame_name), detection_gray)

        current_size = (gray.shape[1], gray.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            print(f"[skip] size mismatch {frame_name}: {current_size} != {image_size}")
            continue

        if args.pattern_type == "staggered-circles":
            found, points = find_staggered_pattern(
                detection_gray, blob_detector, args.detect_scale, row_counts
            )
        else:
            found, points = find_standard_pattern(
                detection_gray,
                args.pattern_type,
                args.pattern_size,
                blob_detector,
                args.detect_scale,
            )

        if found:
            object_points.append(object_template.copy())
            image_points.append(points)
            detected_count += 1
            status = "ok"
        else:
            status = "not found"

        print(f"[{index}] {status} (sharpness {raw_sharpness:.1f}): {frame_name}")

        if args.preview_dir:
            preview = draw_pattern_points(
                image, args.pattern_type, args.pattern_size, points, found
            )
            cv2.imwrite(str(args.preview_dir / frame_name), preview)

        if args.max_frames and detected_count >= args.max_frames:
            break

    if image_size is None or detected_count < 5:
        raise RuntimeError(
            f"Only {detected_count} usable calibration images found. "
            "Use at least 10-15 clear images if possible."
        )

    rms, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )

    np.savez(
        args.output,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rms=rms,
        image_size=np.asarray(image_size),
        pattern_type=args.pattern_type,
        pattern_size=np.asarray(args.pattern_size),
        row_counts=np.asarray(row_counts),
        square_size=args.square_size,
    )

    metadata_path = args.output.with_suffix(".json")
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "rms": float(rms),
                "image_size": image_size,
                "pattern_type": args.pattern_type,
                "pattern_size": args.pattern_size,
                "row_counts": row_counts,
                "grid_spacing": args.square_size,
                "camera_matrix": camera_matrix.tolist(),
                "dist_coeffs": dist_coeffs.tolist(),
                "used_images": detected_count,
                "processed_frames": processed_count,
                "skipped_blurry": skipped_blurry,
                "enhance": args.enhance,
                "blur_threshold": args.blur_threshold,
                "input": str(args.input),
                "frame_step": args.frame_step,
            },
            file,
            indent=2,
        )

    print(f"Used {detected_count}/{processed_count} processed frames/images")
    if skipped_blurry:
        print(f"Skipped {skipped_blurry} blurry images")
    print(f"RMS reprojection error: {rms:.4f}")
    print(f"Wrote calibration to {args.output}")
    print(f"Wrote readable metadata to {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
