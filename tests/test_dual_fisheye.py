from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pycolmap
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from vidmap.datasets.local import LocalImageParser
from vidmap.dual_fisheye import (
    BACK_CAMERA_ID,
    FRONT_CAMERA_ID,
    estimate_trajectory_alignment,
    final_back_from_front,
    mapper_keyframe_names,
    merge_rig_reconstructions,
    run_rig_bundle_adjustment,
)
from vidmap.frontend.loop_closure.retrieval import endpoint_nms_retrieval_pairs, generate_retrieval_pairs


def _rigid(rotation, translation):
    return pycolmap.Rigid3d(pycolmap.Rotation3d(rotation), np.asarray(translation, dtype=np.float64))


def _compose(left, right):
    left_rotation = np.asarray(left.rotation.matrix())
    right_rotation = np.asarray(right.rotation.matrix())
    return _rigid(
        left_rotation @ right_rotation,
        left_rotation @ np.asarray(right.translation) + np.asarray(left.translation),
    )


def _trajectory_reconstruction(poses):
    reconstruction = pycolmap.Reconstruction()
    camera = pycolmap.Camera(
        camera_id=1,
        model="OPENCV_FISHEYE",
        width=100,
        height=100,
        params=[30, 30, 50, 50, 0, 0, 0, 0],
    )
    reconstruction.add_camera_with_trivial_rig(camera)
    image_ids = []
    for image_id, pose in enumerate(poses, start=1):
        image = pycolmap.Image(
            image_id=image_id,
            camera_id=1,
            name=f"{image_id / 30:020.9f}.jpg",
            keypoints=np.array([[50.0, 50.0]]),
        )
        reconstruction.add_image_with_trivial_frame(image, pose)
        image_ids.append(image_id)
    reconstruction.add_point3D(
        np.array([0.0, 0.0, 5.0]),
        pycolmap.Track([pycolmap.TrackElement(image_id, 0) for image_id in image_ids[:2]]),
    )
    return reconstruction


def _synthetic_trajectories():
    extrinsic_rotation = Rotation.from_euler("xyz", [2.0, 177.0, -1.0], degrees=True).as_matrix()
    extrinsic = _rigid(extrinsic_rotation, [0.12, -0.03, 0.02])
    front_poses = []
    back_front_world_poses = []
    for index in range(20):
        rotation = Rotation.from_euler(
            "xyz",
            [0.7 * math.sin(index / 3), 1.2 * math.cos(index / 4), 2.5 * index],
            degrees=True,
        ).as_matrix()
        center = np.array([0.18 * index, 0.3 * math.sin(index / 3), 0.2 * math.cos(index / 5)])
        front_pose = _rigid(rotation, -rotation @ center)
        front_poses.append(front_pose)
        back_front_world_poses.append(_compose(extrinsic, front_pose))

    scale = 1.7
    world_rotation = Rotation.from_euler("xyz", [8.0, -4.0, 13.0], degrees=True).as_matrix()
    world_translation = np.array([1.0, -2.0, 0.5])
    inverse_world = pycolmap.Sim3d(
        1.0 / scale,
        pycolmap.Rotation3d(world_rotation.T),
        -(world_rotation.T @ world_translation) / scale,
    )
    front = _trajectory_reconstruction(front_poses)
    back = _trajectory_reconstruction(back_front_world_poses)
    back.transform(inverse_world)
    return front, back, scale, world_rotation, world_translation, extrinsic


def _rig_bundle_problem():
    reconstruction = pycolmap.Reconstruction()
    for camera_id in (FRONT_CAMERA_ID, BACK_CAMERA_ID):
        reconstruction.add_camera(
            pycolmap.Camera(
                camera_id=camera_id,
                model="OPENCV_FISHEYE",
                width=200,
                height=200,
                params=[65, 65, 100, 100, 0, 0, 0, 0],
            )
        )
    front_sensor = pycolmap.sensor_t(pycolmap.SensorType.CAMERA, FRONT_CAMERA_ID)
    back_sensor = pycolmap.sensor_t(pycolmap.SensorType.CAMERA, BACK_CAMERA_ID)
    true_extrinsic = _rigid(Rotation.from_euler("y", 178, degrees=True).as_matrix(), [0.1, 0.0, 0.0])
    initial_extrinsic = _rigid(Rotation.from_euler("y", 175, degrees=True).as_matrix(), [0.13, 0.01, -0.01])
    rig = pycolmap.Rig()
    rig.rig_id = 1
    rig.add_ref_sensor(front_sensor)
    rig.add_sensor(back_sensor, initial_extrinsic)
    reconstruction.add_rig(rig)

    rig_poses = []
    for frame_index in range(6):
        rotation = Rotation.from_euler("xyz", [frame_index, -0.5 * frame_index, 1.5 * frame_index], degrees=True).as_matrix()
        center = np.array([0.04 * frame_index, 0.01 * frame_index, 0.0])
        rig_poses.append(_rigid(rotation, -rotation @ center))

    front_points = [np.array([x, y, z]) for x in (-0.8, -0.4, 0.0, 0.4, 0.8) for y in (-0.5, 0.0, 0.5) for z in (4.0, 5.0)]
    true_back0 = _compose(true_extrinsic, rig_poses[0])
    back_rotation0 = np.asarray(true_back0.rotation.matrix())
    back_translation0 = np.asarray(true_back0.translation)
    back_points = [
        back_rotation0.T @ (np.array([x, y, z]) - back_translation0)
        for x in (-0.8, -0.4, 0.0, 0.4, 0.8)
        for y in (-0.5, 0.0, 0.5)
        for z in (4.0, 5.0)
    ]
    point_sets = {FRONT_CAMERA_ID: front_points, BACK_CAMERA_ID: back_points}
    sensors = {FRONT_CAMERA_ID: front_sensor, BACK_CAMERA_ID: back_sensor}
    observations = {(camera_id, point_index): [] for camera_id, points in point_sets.items() for point_index in range(len(points))}

    next_image_id = 1
    for frame_id, rig_pose in enumerate(rig_poses, start=1):
        images = []
        frame = pycolmap.Frame(frame_id=frame_id, rig_id=1, rig_from_world=rig_pose)
        for camera_id in (FRONT_CAMERA_ID, BACK_CAMERA_ID):
            image_id = next_image_id
            next_image_id += 1
            frame.add_data_id(pycolmap.data_t(sensors[camera_id], image_id))
            sensor_pose = rig_pose if camera_id == FRONT_CAMERA_ID else _compose(true_extrinsic, rig_pose)
            rotation = np.asarray(sensor_pose.rotation.matrix())
            translation = np.asarray(sensor_pose.translation)
            keypoints = []
            for point_index, xyz in enumerate(point_sets[camera_id]):
                camera_xyz = rotation @ xyz + translation
                xy = reconstruction.camera(camera_id).img_from_cam(camera_xyz)
                point2D_idx = len(keypoints)
                keypoints.append(xy)
                observations[(camera_id, point_index)].append(pycolmap.TrackElement(image_id, point2D_idx))
            images.append((camera_id, image_id, np.asarray(keypoints)))
        frame.finalize_data_ids()
        reconstruction.add_frame(frame)
        for camera_id, image_id, keypoints in images:
            image = pycolmap.Image(
                image_id=image_id,
                camera_id=camera_id,
                name=f"{camera_id}/{frame_id}.jpg",
                keypoints=keypoints,
            )
            image.frame_id = frame_id
            reconstruction.add_image(image)
        reconstruction.register_frame(frame_id)

    for camera_id, points in point_sets.items():
        for point_index, xyz in enumerate(points):
            reconstruction.add_point3D(xyz, pycolmap.Track(observations[(camera_id, point_index)]))
    return reconstruction


class DualFisheyeTest(unittest.TestCase):
    def test_endpoint_nms_uses_exact_radius_neighborhood(self):
        sequence = tuple(str(index) for index in range(8))
        pairs = endpoint_nms_retrieval_pairs(
            [("0", "4", 0.9), ("1", "5", 0.8), ("0", "6", 0.7), ("2", "4", 0.6), ("7", "0", 0.5)],
            sequence,
            radius=1,
        )
        self.assertEqual(pairs, [("0", "4"), ("0", "6"), ("2", "4")])

    def test_vectorized_retrieval_excludes_existing_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "retrieval.h5"
            names = ("a.jpg", "b.jpg", "c.jpg", "d.jpg")
            with h5py.File(path, "w") as hfile:
                for name, descriptor in zip(
                    names,
                    ([1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]),
                    strict=True,
                ):
                    hfile.create_group(name).create_dataset("global_descriptor", data=descriptor)
            pairs = generate_retrieval_pairs(
                names,
                {("b.jpg", "c.jpg"): np.arange(2)},
                (("a.jpg", "b.jpg"),),
                path,
                tcorr_min_matches=1,
                retrieval_min_score=-2.0,
                nquery=1,
            )
            self.assertEqual(pairs, [("a.jpg", "c.jpg"), ("b.jpg", "d.jpg"), ("c.jpg", "d.jpg")])

    def test_keyframe_schedule_read_does_not_mutate_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "database.db"
            database = pycolmap.Database.open(str(path))
            database.write_camera(pycolmap.Camera(camera_id=1, model="PINHOLE", width=10, height=10, params=[5] * 4))
            database.write_image(pycolmap.Image(image_id=1, camera_id=1, name="00000000000.000000000.jpg"))
            database.write_image(pycolmap.Image(image_id=2, camera_id=1, name="00000000000.033366700.jpg"))
            database.close()
            before = hashlib.sha256(path.read_bytes()).digest()
            self.assertEqual(len(mapper_keyframe_names(path)), 2)
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)

    def test_local_parser_supports_legacy_pinhole_and_fisheye(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (100, 100), "white").save(root / "000.jpg")
            for model, params in (
                (None, [50, 50, 50, 50]),
                ("OPENCV_FISHEYE", [30, 30, 50, 50, 0, 0, 0, 0]),
            ):
                camera = {"params": params, "images": "all"}
                if model is not None:
                    camera["model"] = model
                path = root / f"{model or 'PINHOLE'}.yaml"
                path.write_text(yaml.safe_dump({1: camera}))
                parser = LocalImageParser(image_dir=root, intrinsics_path=path)
                self.assertEqual(parser.rec.camera(1).model.name, model or "PINHOLE")

    def test_alignment_and_merge_recover_free_extrinsic(self):
        front, back, scale, world_rotation, world_translation, extrinsic = _synthetic_trajectories()
        result = estimate_trajectory_alignment(front, back)
        self.assertAlmostEqual(result.scale, scale, places=6)
        self.assertLess(Rotation.from_matrix(result.world_rotation @ world_rotation.T).magnitude(), 1e-6)
        self.assertLess(np.linalg.norm(result.world_translation - world_translation), 1e-6)
        expected_rotation = np.asarray(extrinsic.rotation.matrix())
        self.assertLess(Rotation.from_matrix(result.back_from_front_rotation @ expected_rotation.T).magnitude(), 1e-6)
        self.assertLess(np.linalg.norm(result.back_from_front_translation - extrinsic.translation), 1e-6)

        merged, stats = merge_rig_reconstructions(front, back, result)
        self.assertEqual(merged.num_rigs(), 1)
        self.assertEqual(merged.rig(1).num_sensors(), 2)
        self.assertEqual(stats["paired_registered_frames"], 20)
        for point in merged.points3D.values():
            labels = {merged.image(element.image_id).name.split("/", 1)[0] for element in point.track.elements}
            self.assertEqual(len(labels), 1)

    def test_rig_bundle_adjustment_refines_extrinsic(self):
        reconstruction = _rig_bundle_problem()
        initial = final_back_from_front(reconstruction)
        stats = run_rig_bundle_adjustment(reconstruction)
        final = final_back_from_front(reconstruction)
        self.assertLess(stats["final_cost"], stats["initial_cost"])
        self.assertGreater(
            Rotation.from_matrix(
                np.asarray(final.rotation.matrix()) @ np.asarray(initial.rotation.matrix()).T
            ).magnitude(),
            1e-5,
        )


if __name__ == "__main__":
    unittest.main()
