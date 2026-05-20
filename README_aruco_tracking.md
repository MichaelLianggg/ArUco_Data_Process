# ArUco Video Position, Speed, and Direction Tracking

This project reads ArUco markers from a video and exports each detected marker's center position, speed, and movement direction for every frame. When camera calibration data and real marker sizes are provided, it can also estimate metric 3D pose in meters.

## Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

## Quick Pixel-Level Test

No camera calibration is required. Output units are pixels and pixels per second.

```powershell
python .\aruco_video_tracker.py ".\GoPro on Wall\GX010282.MP4" --output-csv wall_tracking.csv --annotated-video wall_annotated.mp4
```

If a 5x5 ArUco marker is used as the reference marker and a 4x4 ArUco marker is used as the moving target, you can detect both dictionaries at the same time:

```powershell
python .\aruco_video_tracker.py ".\GoPro on Wall\GX010282.MP4" `
  --ref 5X5_100 `
  --target 4X4_50 `
  --output-csv relative_tracking.csv `
  --annotated-video relative_annotated.mp4
```

If the ArUco marker is small, strongly tilted, or under uneven lighting, enlarge the detection image and adjust preprocessing:

```powershell
python .\aruco_video_tracker.py ".\GoPro on Wall\GX010282.MP4" `
  --detect-scale 2.0 `
  --detector-preset sensitive `
  --preprocess clahe `
  --output-csv wall_tracking.csv `
  --annotated-video wall_annotated.mp4
```

## Metric 3D Measurement

Two pieces of information are required:

- Camera calibration file: `.npz` or `.json`, containing `camera_matrix` and `dist_coeffs`
- Real ArUco marker side length, in meters. For example, write 5 cm as `0.05`

```powershell
python .\aruco_video_tracker.py ".\GoPro on Wall\GX010282.MP4" `
  --camera camera_calibration.npz `
  --ref 5X5_100 `
  --target 4X4_50 `
  --reference-marker-length 0.08 `
  --target-marker-length 0.05 `
  --reference-id 0 `
  --draw-axis `
  --output-csv wall_tracking_metric.csv `
  --annotated-video wall_annotated_metric.mp4
```

## Output Fields

- `x,y,z`: marker position relative to the camera. Without calibration, only pixel `x,y` are available.
- `vx,vy,vz`: velocity estimated from differences between neighboring frames.
- `speed`: speed magnitude.
- `direction_deg`: movement direction angle in the image plane or camera XY plane, in degrees.
- `yaw_deg`: marker heading angle. This is only exported when 3D pose is available.
- `rel_x,rel_y,rel_z`: position relative to the reference marker. Use `--reference-id` to choose the reference marker. If omitted, the smallest marker ID in the current frame is used.
- `rel_vx,rel_vy,rel_vz`: target marker velocity relative to the reference marker.
- `rel_speed`: relative speed magnitude.
- `rel_direction_deg`: relative movement direction angle.

Note: To obtain reliable metric distances and speeds, use calibration parameters from the same camera that recorded the video, at the same resolution or an equivalent scaled resolution.

## Plotting

After tracking is complete, generate plots from the CSV file:

```powershell
python .\plot_tracking.py ".\canonNearDoor_MVI_0663_tracking.csv" `
  --output-prefix canonNearDoor_MVI_0663
```

This creates:

- `canonNearDoor_MVI_0663_position.png`
- `canonNearDoor_MVI_0663_velocity.png`
- `canonNearDoor_MVI_0663_xy_trajectory.png`
- `canonNearDoor_MVI_0663_direction.png`

## Camera Calibration

First, use the same camera and resolution to capture 10-30 photos of a circular calibration board. Put the photos in one folder, for example `calibration_images`. The photos should cover different distances, positions, and tilt angles.

Then run:

```powershell
python .\calibrate_camera.py ".\calibration_images" `
  --pattern-type symmetric-circles `
  --square-size 0.02 `
  --output camera_calibration.npz `
  --preview-dir calibration_preview
```

If the images come from video frames or the circle centers are blurry, enable enhancement and save the enhanced images for inspection:

```powershell
python .\calibrate_camera.py ".\dotboard" `
  --pattern-type asymmetric-circles `
  --pattern-size 6x5 `
  --square-size 0.02 `
  --detect-scale 3.0 `
  --enhance `
  --blur-threshold 20 `
  --enhanced-dir dotboard_enhanced `
  --output camera_calibration.npz `
  --preview-dir calibration_preview
```

If you already recorded a calibration video, you can pass the video file directly. The script samples frames at the requested interval, and successfully detected frames are used for calibration:

```powershell
python .\calibrate_camera.py ".\calibration_video.mp4" `
  --pattern-type asymmetric-circles `
  --pattern-size 6x5 `
  --square-size 0.02 `
  --frame-step 10 `
  --max-frames 40 `
  --detect-scale 3.0 `
  --enhance `
  --blur-threshold 20 `
  --enhanced-dir calibration_enhanced `
  --output camera_calibration.npz `
  --preview-dir calibration_preview
```

Option notes:

- `--pattern-type symmetric-circles` is for regular rectangular circle grids.
- `--pattern-type asymmetric-circles` is for staggered asymmetric circle grids.
- `--pattern-size` defaults to `9x6`, meaning number of circle centers as columns x rows.
- `--square-size 0.02` is the real distance between neighboring circle centers, in meters.
- `--enhance` denoises, increases contrast, and sharpens images before circle detection.
- `--blur-threshold 20` skips images with low sharpness. A typical threshold range is `20-80`.
- `--frame-step 10` samples one frame every 10 video frames.
- `--max-frames 40` uses at most 40 successfully detected frames.
- `camera_calibration.npz` can be passed directly to the tracking script with `--camera`.

## Tips for Tilted Marker Detection

- Make sure `--dictionary` matches the printed ArUco dictionary, for example `4X4_50` or `5X5_100`.
- If a tilted marker is too small in the frame, try `--detect-scale 2.0` first.
- For reflections, low light, or complex backgrounds, try `--preprocess clahe` or `--preprocess equalize`.
- If there are too many false detections, try `--detector-preset strict --preprocess none --detect-scale 1.0`.
- If the real tilted marker is not detected, try `--detector-preset sensitive`.
- If the black and white marker cells are blurred together by perspective or motion blur, OpenCV may not be able to recover it. Use a closer, sharper, or larger marker recording.
