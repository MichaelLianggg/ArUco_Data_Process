#!/usr/bin/env python
"""Track ArUco markers in a video and estimate relative pose, velocity, and heading."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import cv2
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: cv2. Install dependencies with:\n"
        "  python -m pip install -r requirements.txt"
    ) from exc


ARUCO_DICTS = {
    name.removeprefix("DICT_"): value
    for name, value in vars(cv2.aruco).items()
    if name.startswith("DICT_") and isinstance(value, int)
}


@dataclass
class MarkerState:
    frame: int
    time_s: float
    dictionary: str
    role: str
    marker_id: int
    center: np.ndarray
    position: np.ndarray | None
    yaw_deg: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a video, detect ArUco markers, and export center/pose, "
            "relative position, velocity, and direction."
        )
    )
    parser.add_argument("video", type=Path, help="Input video path.")
    parser.add_argument("--output-csv", type=Path, default=Path("aruco_tracking.csv"))
    parser.add_argument("--annotated-video", type=Path, help="Optional annotated video output.")
    parser.add_argument("--dictionary", default="4X4_50", choices=sorted(ARUCO_DICTS))
    parser.add_argument(
        "--ref",
        "--reference-dictionary",
        dest="reference_dictionary",
        choices=sorted(ARUCO_DICTS),
        help="Dictionary used by reference/base markers, for example 5X5_100.",
    )
    parser.add_argument(
        "--target",
        "--target-dictionary",
        dest="target_dictionary",
        choices=sorted(ARUCO_DICTS),
        help="Dictionary used by moving target markers, for example 4X4_50.",
    )
    parser.add_argument(
        "--marker-length",
        type=float,
        help="Marker side length in meters. Required for metric 3D pose.",
    )
    parser.add_argument(
        "--reference-marker-length",
        type=float,
        help="Reference marker side length in meters. Defaults to --marker-length.",
    )
    parser.add_argument(
        "--target-marker-length",
        type=float,
        help="Target marker side length in meters. Defaults to --marker-length.",
    )
    parser.add_argument(
        "--camera",
        type=Path,
        help=(
            "Camera calibration file (.npz or .json) containing camera_matrix "
            "and dist_coeffs."
        ),
    )
    parser.add_argument(
        "--reference-id",
        type=int,
        help="Marker ID used as relative origin. Defaults to the first marker in each frame.",
    )
    parser.add_argument(
        "--draw-axis",
        action="store_true",
        help="Draw 3D axes when camera calibration and marker length are provided.",
    )
    parser.add_argument(
        "--detect-scale",
        type=float,
        default=1.0,
        help=(
            "Scale frames before detection. Try 1.5 or 2.0 when markers are small "
            "or strongly tilted."
        ),
    )
    parser.add_argument(
        "--detector-preset",
        choices=["strict", "balanced", "sensitive"],
        default="balanced",
        help=(
            "Detection sensitivity. Use strict to reduce false positives, "
            "sensitive only for hard tilted/small markers."
        ),
    )
    parser.add_argument(
        "--preprocess",
        choices=["none", "equalize", "clahe"],
        default="clahe",
        help="Contrast preprocessing before marker detection.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable progress output while processing the video.",
    )
    return parser.parse_args()


def load_calibration(path: Path | None) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    if path is None:
        return None, None

    if path.suffix.lower() == ".npz":
        data = np.load(path)
        return np.asarray(data["camera_matrix"], dtype=np.float64), np.asarray(
            data["dist_coeffs"], dtype=np.float64
        )

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return np.asarray(data["camera_matrix"], dtype=np.float64), np.asarray(
            data["dist_coeffs"], dtype=np.float64
        )

    raise ValueError("Calibration file must be .npz or .json")


def set_if_available(parameters, name: str, value) -> None:
    if hasattr(parameters, name):
        setattr(parameters, name, value)


def make_detector(dictionary_name: str, preset: str = "balanced"):
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[dictionary_name])
    parameters = cv2.aruco.DetectorParameters()

    # Wider thresholds help difficult frames, but overly loose geometry/error
    # settings can turn background rectangles into false marker detections.
    presets = {
        "strict": {
            "adaptiveThreshWinSizeMax": 31,
            "minMarkerPerimeterRate": 0.04,
            "polygonalApproxAccuracyRate": 0.035,
            "minCornerDistanceRate": 0.05,
            "minDistanceToBorder": 4,
            "errorCorrectionRate": 0.35,
            "maxErroneousBitsInBorderRate": 0.20,
        },
        "balanced": {
            "adaptiveThreshWinSizeMax": 41,
            "minMarkerPerimeterRate": 0.025,
            "polygonalApproxAccuracyRate": 0.05,
            "minCornerDistanceRate": 0.04,
            "minDistanceToBorder": 3,
            "errorCorrectionRate": 0.50,
            "maxErroneousBitsInBorderRate": 0.25,
        },
        "sensitive": {
            "adaptiveThreshWinSizeMax": 53,
            "minMarkerPerimeterRate": 0.015,
            "polygonalApproxAccuracyRate": 0.08,
            "minCornerDistanceRate": 0.02,
            "minDistanceToBorder": 2,
            "errorCorrectionRate": 0.80,
            "maxErroneousBitsInBorderRate": 0.35,
        },
    }
    selected = presets[preset]

    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = selected["adaptiveThreshWinSizeMax"]
    parameters.adaptiveThreshWinSizeStep = 4
    parameters.adaptiveThreshConstant = 7
    parameters.minMarkerPerimeterRate = selected["minMarkerPerimeterRate"]
    parameters.maxMarkerPerimeterRate = 4.0
    parameters.polygonalApproxAccuracyRate = selected["polygonalApproxAccuracyRate"]
    parameters.minCornerDistanceRate = selected["minCornerDistanceRate"]
    parameters.minDistanceToBorder = selected["minDistanceToBorder"]
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 5
    parameters.cornerRefinementMaxIterations = 50
    parameters.cornerRefinementMinAccuracy = 0.01
    parameters.errorCorrectionRate = selected["errorCorrectionRate"]
    set_if_available(
        parameters,
        "maxErroneousBitsInBorderRate",
        selected["maxErroneousBitsInBorderRate"],
    )

    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, parameters)
    return dictionary, parameters


def detect_markers(detector, gray: np.ndarray):
    if hasattr(cv2.aruco, "ArucoDetector") and hasattr(detector, "detectMarkers"):
        return detector.detectMarkers(gray)
    dictionary, parameters = detector
    return cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)


def preprocess_gray(gray: np.ndarray, mode: str) -> np.ndarray:
    if mode == "equalize":
        return cv2.equalizeHist(gray)
    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)
    return gray


def detect_markers_scaled(
    detector,
    gray: np.ndarray,
    scale: float,
    preprocess: str,
):
    if scale <= 0:
        raise ValueError("--detect-scale must be greater than 0")

    detection_gray = preprocess_gray(gray, preprocess)
    if scale != 1.0:
        detection_gray = cv2.resize(
            detection_gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
        )

    corners, ids, rejected = detect_markers(detector, detection_gray)
    if scale != 1.0 and corners:
        corners = [corner / scale for corner in corners]
    return corners, ids, rejected


def estimate_pose(
    corners: Iterable[np.ndarray],
    marker_length: float | None,
    camera_matrix: np.ndarray | None,
    dist_coeffs: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if marker_length is None or camera_matrix is None or dist_coeffs is None:
        return None, None

    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
        list(corners), marker_length, camera_matrix, dist_coeffs
    )
    return rvecs.reshape(-1, 3), tvecs.reshape(-1, 3)


def yaw_from_rvec(rvec: np.ndarray) -> float:
    rotation, _ = cv2.Rodrigues(rvec)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return math.degrees(yaw)


def heading_from_vector(vector: np.ndarray) -> float:
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def open_writer(
    path: Path | None, capture: cv2.VideoCapture, width: int, height: int, fps: float
):
    if path is None:
        return None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps or 30.0, (width, height))


def select_reference(
    states: list[MarkerState], reference_id: int | None
) -> MarkerState | None:
    if not states:
        return None
    if reference_id is None:
        return min(states, key=lambda state: state.marker_id)
    return next((state for state in states if state.marker_id == reference_id), None)


def marker_key(state: MarkerState) -> tuple[str, int]:
    return state.role, state.marker_id


def state_vector(state: MarkerState) -> tuple[np.ndarray, str]:
    if state.position is not None:
        return state.position, "m"
    return state.center, "px"


def append_detected_states(
    frame: np.ndarray,
    corners: list[np.ndarray],
    ids: np.ndarray | None,
    dictionary_name: str,
    role: str,
    marker_length: float | None,
    camera_matrix: np.ndarray | None,
    dist_coeffs: np.ndarray | None,
    draw_axis: bool,
    frame_index: int,
    time_s: float,
) -> list[MarkerState]:
    if ids is None or len(ids) == 0:
        return []

    rvecs, tvecs = estimate_pose(corners, marker_length, camera_matrix, dist_coeffs)
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    states: list[MarkerState] = []
    for i, detected_id in enumerate(ids.flatten()):
        marker_corners = corners[i].reshape(4, 2)
        center = marker_corners.mean(axis=0)
        position = tvecs[i].copy() if tvecs is not None else None
        yaw_deg = yaw_from_rvec(rvecs[i]) if rvecs is not None else None
        states.append(
            MarkerState(
                frame=frame_index,
                time_s=time_s,
                dictionary=dictionary_name,
                role=role,
                marker_id=int(detected_id),
                center=center,
                position=position,
                yaw_deg=yaw_deg,
            )
        )

        if tvecs is not None and draw_axis:
            cv2.drawFrameAxes(
                frame,
                camera_matrix,
                dist_coeffs,
                rvecs[i],
                tvecs[i],
                marker_length * 0.5,
            )

    return states


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:d}:{seconds:02d}"


def print_progress(
    frame_index: int,
    total_frames: int,
    start_time: float,
    force: bool = False,
) -> None:
    if total_frames <= 0:
        return

    now = time.monotonic()
    elapsed = now - start_time
    processed = frame_index + 1
    percent = min(100.0, processed / total_frames * 100.0)
    fps_now = processed / elapsed if elapsed > 0 else 0.0
    remaining = (total_frames - processed) / fps_now if fps_now > 0 else 0.0

    if force or processed == total_frames:
        end = "\n"
    else:
        end = "\r"

    print(
        "Processing "
        f"{percent:6.2f}% "
        f"({processed}/{total_frames} frames) "
        f"elapsed {format_duration(elapsed)} "
        f"eta {format_duration(remaining)}",
        end=end,
        flush=True,
    )


def main() -> int:
    args = parse_args()
    camera_matrix, dist_coeffs = load_calibration(args.camera)
    reference_marker_length = args.reference_marker_length or args.marker_length
    target_marker_length = args.target_marker_length or args.marker_length
    dual_dictionary_mode = bool(args.reference_dictionary or args.target_dictionary)

    if dual_dictionary_mode:
        reference_dictionary = args.reference_dictionary or "5X5_100"
        target_dictionary = args.target_dictionary or "4X4_50"
        detection_configs = [
            (
                "reference",
                reference_dictionary,
                make_detector(reference_dictionary, args.detector_preset),
                reference_marker_length,
            ),
            (
                "target",
                target_dictionary,
                make_detector(target_dictionary, args.detector_preset),
                target_marker_length,
            ),
        ]
        metric_pose_enabled = (
            reference_marker_length is not None
            and target_marker_length is not None
            and camera_matrix is not None
            and dist_coeffs is not None
        )
    else:
        detection_configs = [
            (
                "marker",
                args.dictionary,
                make_detector(args.dictionary, args.detector_preset),
                args.marker_length,
            )
        ]
        metric_pose_enabled = (
            args.marker_length is not None
            and camera_matrix is not None
            and dist_coeffs is not None
        )

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"Could not open video: {args.video}", file=sys.stderr)
        return 1

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_writer(args.annotated_video, capture, width, height, fps)

    previous: dict[tuple[str, int], MarkerState] = {}
    rows: list[dict[str, float | int | str]] = []
    frame_index = 0
    start_time = time.monotonic()
    last_progress_time = start_time

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        time_s = frame_index / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        frame_states: list[MarkerState] = []
        for role, dictionary_name, detector, marker_length in detection_configs:
            corners, ids, _ = detect_markers_scaled(
                detector, gray, args.detect_scale, args.preprocess
            )
            frame_states.extend(
                append_detected_states(
                    frame=frame,
                    corners=corners,
                    ids=ids,
                    dictionary_name=dictionary_name,
                    role=role,
                    marker_length=marker_length,
                    camera_matrix=camera_matrix,
                    dist_coeffs=dist_coeffs,
                    draw_axis=args.draw_axis,
                    frame_index=frame_index,
                    time_s=time_s,
                )
            )

        reference_candidates = [
            state
            for state in frame_states
            if state.role == "reference" or not dual_dictionary_mode
        ]
        reference = select_reference(reference_candidates, args.reference_id)

        for state in frame_states:
            previous_state = previous.get(marker_key(state))
            dt = state.time_s - previous_state.time_s if previous_state else 0.0

            current_vector, unit = state_vector(state)
            previous_vector = None
            if previous_state is not None:
                previous_vector, previous_unit = state_vector(previous_state)
                if previous_unit != unit:
                    previous_vector = None

            velocity = (
                (current_vector - previous_vector) / dt
                if previous_vector is not None and dt > 0
                else np.zeros_like(current_vector, dtype=float)
            )

            relative = None
            relative_velocity = None
            if reference is not None and marker_key(reference) != marker_key(state):
                reference_vector, reference_unit = state_vector(reference)
                if reference_unit == unit:
                    relative = current_vector - reference_vector

                    previous_reference = previous.get(marker_key(reference))
                    reference_previous_vector = None
                    if previous_reference is not None:
                        reference_previous_vector, reference_previous_unit = state_vector(
                            previous_reference
                        )
                        if reference_previous_unit != unit:
                            reference_previous_vector = None

                    reference_dt = (
                        reference.time_s - previous_reference.time_s
                        if previous_reference is not None
                        else 0.0
                    )
                    reference_velocity = (
                        (reference_vector - reference_previous_vector) / reference_dt
                        if reference_previous_vector is not None and reference_dt > 0
                        else np.zeros_like(reference_vector, dtype=float)
                    )
                    relative_velocity = velocity - reference_velocity

            speed = float(np.linalg.norm(velocity))
            direction_deg = heading_from_vector(velocity[:2]) if speed > 0 else ""
            relative_speed = (
                float(np.linalg.norm(relative_velocity))
                if relative_velocity is not None
                else ""
            )
            relative_direction_deg = (
                heading_from_vector(relative_velocity[:2])
                if relative_velocity is not None
                and float(np.linalg.norm(relative_velocity)) > 0
                else ""
            )

            row = {
                "frame": state.frame,
                "time_s": round(state.time_s, 6),
                "role": state.role,
                "dictionary": state.dictionary,
                "id": state.marker_id,
                "unit": unit,
                "x": float(current_vector[0]),
                "y": float(current_vector[1]),
                "z": float(current_vector[2]) if len(current_vector) == 3 else "",
                "vx": float(velocity[0]),
                "vy": float(velocity[1]),
                "vz": float(velocity[2]) if len(velocity) == 3 else "",
                "speed": speed,
                "direction_deg": direction_deg,
                "yaw_deg": state.yaw_deg if state.yaw_deg is not None else "",
                "reference_id": reference.marker_id if reference else "",
                "reference_dictionary": reference.dictionary if reference else "",
                "rel_x": float(relative[0]) if relative is not None else "",
                "rel_y": float(relative[1]) if relative is not None else "",
                "rel_z": float(relative[2])
                if relative is not None and len(relative) == 3
                else "",
                "rel_vx": float(relative_velocity[0])
                if relative_velocity is not None
                else "",
                "rel_vy": float(relative_velocity[1])
                if relative_velocity is not None
                else "",
                "rel_vz": float(relative_velocity[2])
                if relative_velocity is not None and len(relative_velocity) == 3
                else "",
                "rel_speed": relative_speed,
                "rel_direction_deg": relative_direction_deg,
            }
            rows.append(row)

            label = f"{state.role} {state.marker_id} v={speed:.2f}{unit}/s"
            color = (0, 255, 0) if state.role == "reference" else (0, 255, 255)
            cv2.putText(
                frame,
                label,
                tuple(np.round(state.center).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        previous.update({marker_key(state): state for state in frame_states})

        if writer is not None:
            writer.write(frame)

        now = time.monotonic()
        if not args.quiet and (
            now - last_progress_time >= 0.5
            or (total_frames > 0 and frame_index + 1 >= total_frames)
        ):
            print_progress(frame_index, total_frames, start_time)
            last_progress_time = now

        frame_index += 1

    capture.release()
    if writer is not None:
        writer.release()

    if not args.quiet:
        print_progress(max(frame_index - 1, 0), total_frames, start_time, force=True)

    fieldnames = [
        "frame",
        "time_s",
        "role",
        "dictionary",
        "id",
        "unit",
        "x",
        "y",
        "z",
        "vx",
        "vy",
        "vz",
        "speed",
        "direction_deg",
        "yaw_deg",
        "reference_id",
        "reference_dictionary",
        "rel_x",
        "rel_y",
        "rel_z",
        "rel_vx",
        "rel_vy",
        "rel_vz",
        "rel_speed",
        "rel_direction_deg",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as file:
        writer_csv = csv.DictWriter(file, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    print(f"Wrote {len(rows)} marker observations to {args.output_csv}")
    if args.annotated_video:
        print(f"Wrote annotated video to {args.annotated_video}")
    if not metric_pose_enabled:
        print(
            "Metric 3D pose was not enabled. Provide --camera and --marker-length "
            "to output meters instead of pixels."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
