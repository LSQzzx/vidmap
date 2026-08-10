"""Synchronized dual-fisheye reconstruction and rig fusion helpers."""

from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
import yaml
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vidmap.datasets.frame_names import timestamp_from_image_name

FRONT_CAMERA_ID = 1
BACK_CAMERA_ID = 2
RIG_ID = 1


@dataclass(frozen=True)
class TrajectoryAlignment:
    """Back-world similarity and constant back-from-front sensor pose."""

    scale: float
    world_rotation: np.ndarray
    world_translation: np.ndarray
    back_from_front_rotation: np.ndarray
    back_from_front_translation: np.ndarray
    paired_frames: int
    initial_cost: float
    final_cost: float
    jacobian_rank: int

    @property
    def back_world_to_front_world(self) -> pycolmap.Sim3d:
        return pycolmap.Sim3d(
            self.scale,
            pycolmap.Rotation3d(self.world_rotation),
            self.world_translation,
        )

    @property
    def back_from_front(self) -> pycolmap.Rigid3d:
        return pycolmap.Rigid3d(
            pycolmap.Rotation3d(self.back_from_front_rotation),
            self.back_from_front_translation,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "scale": self.scale,
            "world_rotation": self.world_rotation.tolist(),
            "world_translation": self.world_translation.tolist(),
            "back_from_front": rigid3d_dict(self.back_from_front),
            "paired_frames": self.paired_frames,
            "initial_cost": self.initial_cost,
            "final_cost": self.final_cost,
            "jacobian_rank": self.jacobian_rank,
        }


def probe_video(path: str | Path) -> dict[str, object]:
    """Return the video fields needed to reject unsynchronized inputs early."""
    path = Path(path).expanduser().resolve()
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise FileNotFoundError("FFprobe is required for dual-fisheye input validation")
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration,start_time",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    try:
        stream = json.loads(result.stdout)["streams"][0]
        metadata = {
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "avg_frame_rate": str(stream["avg_frame_rate"]),
            "nb_frames": int(stream["nb_frames"]),
            "duration": float(stream["duration"]),
            "start_time": float(stream.get("start_time", 0.0)),
        }
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"FFprobe returned incomplete video metadata for {path}") from error
    if (
        metadata["width"] <= 0
        or metadata["height"] <= 0
        or metadata["nb_frames"] <= 1
        or not math.isfinite(metadata["duration"])
        or metadata["duration"] <= 0
    ):
        raise ValueError(f"Invalid video metadata for {path}: {metadata!r}")
    return metadata


def validate_video_pair(front_path: str | Path, back_path: str | Path) -> dict[str, object]:
    """Require matching stream metadata before either video reaches the GPU."""
    front = probe_video(front_path)
    back = probe_video(back_path)
    exact_fields = ("width", "height", "avg_frame_rate", "nb_frames")
    mismatches = {field: (front[field], back[field]) for field in exact_fields if front[field] != back[field]}
    for field in ("duration", "start_time"):
        if not math.isclose(float(front[field]), float(back[field]), rel_tol=0.0, abs_tol=1e-6):
            mismatches[field] = (front[field], back[field])
    if mismatches:
        raise ValueError(f"Front/back videos are not frame-synchronized: {mismatches!r}")
    return {"front": front, "back": back}


def validate_decoded_pair(front_dir: str | Path, back_dir: str | Path) -> tuple[str, ...]:
    """Require identical normalized presentation timestamps after decoding."""
    from vidmap.reconstruction import decoded_video_frame_timestamps

    front = decoded_video_frame_timestamps(front_dir)
    back = decoded_video_frame_timestamps(back_dir)
    if front is None or back is None:
        raise ValueError("Dual-fisheye decoding must preserve frame timestamp manifests")
    front_names = tuple(front)
    if front_names != tuple(back):
        raise ValueError("Front/back decoded image names differ")
    front_times = np.fromiter(front.values(), dtype=np.float64)
    back_times = np.fromiter(back.values(), dtype=np.float64)
    if not np.array_equal(front_times, back_times):
        raise ValueError("Front/back decoded frame timestamps differ")
    return front_names


def write_nominal_fisheye_intrinsics(
    image_dir: str | Path,
    output: str | Path,
    *,
    fov_deg: float,
) -> Path:
    """Write one shared OPENCV_FISHEYE camera initialized from nominal FOV."""
    if not math.isfinite(fov_deg) or not 90.0 < fov_deg < 360.0:
        raise ValueError("fisheye FOV must be finite and between 90 and 360 degrees")
    image_dir = Path(image_dir)
    image_path = next(
        (entry for entry in sorted(image_dir.iterdir()) if entry.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        None,
    )
    if image_path is None:
        raise FileNotFoundError(f"No decoded image found under {image_dir}")
    with Image.open(image_path) as image:
        width, height = image.size
    focal = (min(width, height) / 2.0) / math.radians(fov_deg / 2.0)
    payload = {
        1: {
            "model": "OPENCV_FISHEYE",
            "params": [focal, focal, width / 2.0, height / 2.0, 0.0, 0.0, 0.0, 0.0],
            "images": "all",
        }
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    return output


def mapper_keyframe_names(database_path: str | Path) -> tuple[str, ...]:
    """Read the exact image schedule published by one frontend."""
    database_path = Path(database_path).resolve()
    with sqlite3.connect(f"file:{database_path}?mode=ro", uri=True) as database:
        names = [str(row[0]) for row in database.execute("SELECT name FROM images")]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Reference frontend did not publish a usable unique keyframe sequence")
    return tuple(sorted(names, key=timestamp_from_image_name))


def _registered_images_by_name(reconstruction: pycolmap.Reconstruction) -> dict[str, pycolmap.Image]:
    return {
        reconstruction.image(image_id).name: reconstruction.image(image_id)
        for image_id in reconstruction.reg_image_ids()
    }


def _pose_arrays(image: pycolmap.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose = image.cam_from_world()
    rotation = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    translation = np.asarray(pose.translation, dtype=np.float64)
    center = -rotation.T @ translation
    return rotation, translation, center


def _umeyama(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_zero = source - source_mean
    target_zero = target - target_mean
    covariance = source_zero.T @ target_zero / len(source)
    left, singular, right_t = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(right_t.T @ left.T) < 0:
        correction[-1, -1] = -1
    rotation = right_t.T @ correction @ left.T
    variance = np.mean(np.sum(source_zero**2, axis=1))
    if variance <= 1e-12:
        raise ValueError("Synchronized trajectory has no translational extent")
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Could not estimate a positive inter-trajectory scale")
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def estimate_trajectory_alignment(
    front_reconstruction: pycolmap.Reconstruction,
    back_reconstruction: pycolmap.Reconstruction,
    *,
    minimum_pairs: int = 10,
) -> TrajectoryAlignment:
    """Jointly fit world Sim(3) and one unconstrained 6DoF rig extrinsic."""
    front_by_name = _registered_images_by_name(front_reconstruction)
    back_by_name = _registered_images_by_name(back_reconstruction)
    common_names = sorted(set(front_by_name) & set(back_by_name), key=timestamp_from_image_name)
    if len(common_names) < minimum_pairs:
        raise ValueError(
            f"Dual-fisheye alignment requires at least {minimum_pairs} synchronized registered frames; "
            f"got {len(common_names)}"
        )

    front_rotations = []
    front_centers = []
    back_rotations = []
    back_centers = []
    for name in common_names:
        front_rotation, _front_translation, front_center = _pose_arrays(front_by_name[name])
        back_rotation, _back_translation, back_center = _pose_arrays(back_by_name[name])
        front_rotations.append(front_rotation)
        front_centers.append(front_center)
        back_rotations.append(back_rotation)
        back_centers.append(back_center)
    front_rotations = np.asarray(front_rotations)
    front_centers = np.asarray(front_centers)
    back_rotations = np.asarray(back_rotations)
    back_centers = np.asarray(back_centers)

    scale0, world_rotation0, world_translation0 = _umeyama(back_centers, front_centers)
    transformed_back_rotations = back_rotations @ world_rotation0.T
    extrinsic_rotations = transformed_back_rotations @ np.transpose(front_rotations, (0, 2, 1))
    back_from_front_rotation0 = Rotation.from_matrix(extrinsic_rotations).mean().as_matrix()
    transformed_back_centers = scale0 * (world_rotation0 @ back_centers.T).T + world_translation0
    extrinsic_translations = [
        -back_from_front_rotation0 @ front_rotation @ (back_center - front_center)
        for front_rotation, front_center, back_center in zip(
            front_rotations,
            front_centers,
            transformed_back_centers,
            strict=True,
        )
    ]
    back_from_front_translation0 = np.median(np.asarray(extrinsic_translations), axis=0)

    path_steps = np.linalg.norm(np.diff(front_centers, axis=0), axis=1)
    center_scale = max(float(np.median(path_steps[path_steps > 1e-9])) if np.any(path_steps > 1e-9) else 0.0, 1e-3)

    initial = np.concatenate(
        [
            Rotation.from_matrix(world_rotation0).as_rotvec(),
            [math.log(scale0)],
            world_translation0,
            Rotation.from_matrix(back_from_front_rotation0).as_rotvec(),
            back_from_front_translation0,
        ]
    )

    def residuals(parameters: np.ndarray) -> np.ndarray:
        world_rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
        scale = math.exp(float(parameters[3]))
        world_translation = parameters[4:7]
        extrinsic_rotation = Rotation.from_rotvec(parameters[7:10]).as_matrix()
        extrinsic_translation = parameters[10:13]
        transformed_rotations = back_rotations @ world_rotation.T
        predicted_rotations = extrinsic_rotation @ front_rotations
        rotation_errors = Rotation.from_matrix(
            transformed_rotations @ np.transpose(predicted_rotations, (0, 2, 1))
        ).as_rotvec()
        transformed_centers = scale * (world_rotation @ back_centers.T).T + world_translation
        predicted_centers = front_centers - np.einsum(
            "nij,j->ni",
            np.transpose(predicted_rotations, (0, 2, 1)),
            extrinsic_translation,
        )
        center_errors = (transformed_centers - predicted_centers) / center_scale
        return np.concatenate((rotation_errors.ravel(), center_errors.ravel()))

    initial_cost = 0.5 * float(np.dot(residuals(initial), residuals(initial)))
    solved = least_squares(
        residuals,
        initial,
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
        max_nfev=1000,
    )
    jacobian_rank = int(np.linalg.matrix_rank(solved.jac))
    if not solved.success or not np.isfinite(solved.x).all():
        raise RuntimeError(f"Dual-fisheye trajectory alignment failed: {solved.message}")
    if jacobian_rank < len(initial):
        raise ValueError(
            f"Dual-fisheye trajectory is degenerate for 6DoF self-calibration: "
            f"Jacobian rank {jacobian_rank}/{len(initial)}"
        )

    parameters = solved.x
    return TrajectoryAlignment(
        scale=math.exp(float(parameters[3])),
        world_rotation=Rotation.from_rotvec(parameters[:3]).as_matrix(),
        world_translation=parameters[4:7].copy(),
        back_from_front_rotation=Rotation.from_rotvec(parameters[7:10]).as_matrix(),
        back_from_front_translation=parameters[10:13].copy(),
        paired_frames=len(common_names),
        initial_cost=initial_cost,
        final_cost=float(solved.cost),
        jacobian_rank=jacobian_rank,
    )


def _shared_camera(
    reconstruction: pycolmap.Reconstruction,
    image_ids: list[int],
    camera_id: int,
) -> pycolmap.Camera:
    cameras = [reconstruction.camera(reconstruction.image(image_id).camera_id) for image_id in image_ids]
    signatures = {(int(camera.model), int(camera.width), int(camera.height), len(camera.params)) for camera in cameras}
    if len(signatures) != 1:
        raise ValueError("A dual-fisheye stream must use one camera model and image size")
    first = cameras[0]
    params = np.median(np.stack([np.asarray(camera.params) for camera in cameras]), axis=0)
    camera = pycolmap.Camera(
        camera_id=camera_id,
        model=first.model,
        width=first.width,
        height=first.height,
        params=params,
        has_prior_focal_length=True,
    )
    if not camera.verify_params():
        raise ValueError(f"Merged camera {camera_id} has invalid parameters")
    return camera


def _rig_from_world_from_back(back_from_world: pycolmap.Rigid3d, back_from_front: pycolmap.Rigid3d):
    back_rotation = np.asarray(back_from_world.rotation.matrix())
    back_translation = np.asarray(back_from_world.translation)
    extrinsic_rotation = np.asarray(back_from_front.rotation.matrix())
    extrinsic_translation = np.asarray(back_from_front.translation)
    rig_rotation = extrinsic_rotation.T @ back_rotation
    rig_translation = extrinsic_rotation.T @ (back_translation - extrinsic_translation)
    return pycolmap.Rigid3d(pycolmap.Rotation3d(rig_rotation), rig_translation)


def merge_rig_reconstructions(
    front_reconstruction: pycolmap.Reconstruction,
    back_reconstruction: pycolmap.Reconstruction,
    alignment: TrajectoryAlignment,
) -> tuple[pycolmap.Reconstruction, dict[str, int]]:
    """Transform Back into Front world and merge disjoint tracks into one rig."""
    back_reconstruction.transform(alignment.back_world_to_front_world)
    front_by_name = _registered_images_by_name(front_reconstruction)
    back_by_name = _registered_images_by_name(back_reconstruction)
    if not front_by_name or not back_by_name:
        raise ValueError("Both streams need registered images before rig fusion")

    merged = pycolmap.Reconstruction()
    front_ids = [image.image_id for image in front_by_name.values()]
    back_ids = [image.image_id for image in back_by_name.values()]
    merged.add_camera(_shared_camera(front_reconstruction, front_ids, FRONT_CAMERA_ID))
    merged.add_camera(_shared_camera(back_reconstruction, back_ids, BACK_CAMERA_ID))

    front_sensor = pycolmap.sensor_t(pycolmap.SensorType.CAMERA, FRONT_CAMERA_ID)
    back_sensor = pycolmap.sensor_t(pycolmap.SensorType.CAMERA, BACK_CAMERA_ID)
    rig = pycolmap.Rig()
    rig.rig_id = RIG_ID
    rig.add_ref_sensor(front_sensor)
    rig.add_sensor(back_sensor, alignment.back_from_front)
    merged.add_rig(rig)

    source_to_merged: dict[tuple[str, int], int] = {}
    names = sorted(set(front_by_name) | set(back_by_name), key=timestamp_from_image_name)
    next_image_id = 1
    paired_frames = 0
    for frame_id, name in enumerate(names, start=1):
        front_image = front_by_name.get(name)
        back_image = back_by_name.get(name)
        if front_image is not None and back_image is not None:
            paired_frames += 1
        if front_image is not None:
            rig_from_world = front_image.cam_from_world()
        elif back_image is not None:
            rig_from_world = _rig_from_world_from_back(back_image.cam_from_world(), alignment.back_from_front)
        else:  # pragma: no cover - names is built from these mappings
            continue

        entries = []
        if front_image is not None:
            entries.append(("front", front_image, front_sensor, FRONT_CAMERA_ID))
        if back_image is not None:
            entries.append(("back", back_image, back_sensor, BACK_CAMERA_ID))
        assigned = []
        frame = pycolmap.Frame(frame_id=frame_id, rig_id=RIG_ID, rig_from_world=rig_from_world)
        for label, source_image, sensor, camera_id in entries:
            image_id = next_image_id
            next_image_id += 1
            frame.add_data_id(pycolmap.data_t(sensor, image_id))
            assigned.append((label, source_image, camera_id, image_id))
            source_to_merged[(label, int(source_image.image_id))] = image_id
        frame.finalize_data_ids()
        merged.add_frame(frame)
        for label, source_image, camera_id, image_id in assigned:
            keypoints = np.asarray([point.xy for point in source_image.points2D], dtype=np.float64).reshape(-1, 2)
            image = pycolmap.Image(
                name=f"{label}/{source_image.name}",
                camera_id=camera_id,
                image_id=image_id,
                keypoints=keypoints,
            )
            image.frame_id = frame_id
            merged.add_image(image)
        merged.register_frame(frame_id)

    for label, source in (("front", front_reconstruction), ("back", back_reconstruction)):
        for point3D_id in sorted(int(value) for value in source.point3D_ids()):
            point = source.point3D(point3D_id)
            track = [
                pycolmap.TrackElement(source_to_merged[(label, int(element.image_id))], int(element.point2D_idx))
                for element in point.track.elements
                if (label, int(element.image_id)) in source_to_merged
            ]
            if len(track) < 2:
                continue
            merged_point_id = merged.add_point3D(
                np.asarray(point.xyz),
                pycolmap.Track(track),
                np.asarray(point.color, dtype=np.uint8),
            )
            if point.has_error:
                merged.point3D(merged_point_id).error = float(point.error)

    if not merged.is_valid():
        raise RuntimeError("Merged dual-fisheye reconstruction is invalid")
    return merged, {
        "front_registered_images": len(front_by_name),
        "back_registered_images": len(back_by_name),
        "paired_registered_frames": paired_frames,
        "merged_images": merged.num_reg_images(),
        "merged_points3D": merged.num_points3D(),
    }


def run_rig_bundle_adjustment(reconstruction: pycolmap.Reconstruction) -> dict[str, object]:
    """Refine the common rig trajectory, per-stream intrinsics, and one extrinsic."""
    config = pycolmap.BundleAdjustmentConfig()
    for image_id in reconstruction.reg_image_ids():
        config.add_image(image_id)
    config.set_variable_cam_intrinsics(FRONT_CAMERA_ID)
    config.set_variable_cam_intrinsics(BACK_CAMERA_ID)
    back_sensor = pycolmap.sensor_t(pycolmap.SensorType.CAMERA, BACK_CAMERA_ID)
    config.set_variable_sensor_from_rig_pose(back_sensor)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)

    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = True
    options.refine_principal_point = False
    options.refine_extra_params = True
    options.refine_rig_from_world = True
    options.refine_sensor_from_rig = True
    options.refine_points3D = True
    options.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    options.ceres.loss_function_scale = 1.0
    adjuster = pycolmap.create_default_bundle_adjuster(options, config, reconstruction)
    summary = adjuster.solve()
    if not summary.is_solution_usable():
        raise RuntimeError(f"Rig bundle adjustment failed: {summary.brief_report()}")
    report = summary.brief_report()
    costs = re.search(r"Initial cost:\s*([+\-0-9.eE]+), Final cost:\s*([+\-0-9.eE]+)", report)
    if costs is None:
        raise RuntimeError(f"Could not read Rig BA costs: {report}")
    initial_cost, final_cost = map(float, costs.groups())
    if not math.isfinite(final_cost) or final_cost >= initial_cost:
        raise RuntimeError(f"Rig bundle adjustment did not lower its cost: {report}")
    return {
        "summary": report,
        "num_residuals": int(summary.num_residuals),
        "initial_cost": initial_cost,
        "final_cost": final_cost,
    }


def rigid3d_dict(pose: pycolmap.Rigid3d) -> dict[str, object]:
    rotation = np.asarray(pose.rotation.matrix(), dtype=np.float64)
    translation = np.asarray(pose.translation, dtype=np.float64)
    return {
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        "rotation_angle_deg": float(np.degrees(Rotation.from_matrix(rotation).magnitude())),
    }


def final_back_from_front(reconstruction: pycolmap.Reconstruction) -> pycolmap.Rigid3d:
    sensor = pycolmap.sensor_t(pycolmap.SensorType.CAMERA, BACK_CAMERA_ID)
    return reconstruction.rig(RIG_ID).sensor_from_rig(sensor)
