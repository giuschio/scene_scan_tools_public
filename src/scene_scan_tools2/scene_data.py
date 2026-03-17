"""Scene capture and reconstruction helpers for scene_scan_tools2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Sequence

os.environ.setdefault("QT_LOGGING_RULES", "*.warning=false")

import cv2
import numpy as np
import open3d as o3d
from scipy.io import savemat

from apriltag_bundle_detector.solver import AprilTagBundleDetector
from realsense_utils2 import SceneCamera

DEFAULT_FACTOR_DEPTH = 1000.0

def crop_pcd(
    pcd: o3d.geometry.PointCloud,
    min_bounds: Sequence[float],
    max_bounds: Sequence[float],
) -> o3d.geometry.PointCloud:
    pts = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    box_mask = (
        (pts[:, 0] >= min_bounds[0]) & (pts[:, 0] <= max_bounds[0]) &
        (pts[:, 1] >= min_bounds[1]) & (pts[:, 1] <= max_bounds[1]) &
        (pts[:, 2] >= min_bounds[2]) & (pts[:, 2] <= max_bounds[2])
    ).flatten()

    cropped_pcd = o3d.geometry.PointCloud()
    cropped_pcd.points = o3d.utility.Vector3dVector(pts[box_mask])
    cropped_pcd.colors = o3d.utility.Vector3dVector(colors[box_mask])
    return cropped_pcd

def _camera_matrix_from_intrinsics(color_intrinsics: dict[str, float]) -> np.ndarray:
    return np.array(
        [
            [color_intrinsics["fx"], 0.0, color_intrinsics["cx"]],
            [0.0, color_intrinsics["fy"], color_intrinsics["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _next_scene_folder(log_folder: Path) -> Path:
    existing = []
    if log_folder.exists():
        for child in log_folder.iterdir():
            if child.is_dir() and child.name.startswith("scene_"):
                suffix = child.name.removeprefix("scene_")
                if suffix.isdigit():
                    existing.append(int(suffix))
    idx = max(existing) + 1 if existing else 0
    return log_folder / f"scene_{idx}"


class SceneData:
    def __init__(
        self,
        scene_folder: str | os.PathLike[str],
    ) -> None:
        self.scene_folder = str(scene_folder)
        self.color_intrinsics: Optional[dict[str, float]] = None
        self.factor_depth = DEFAULT_FACTOR_DEPTH
        self.rgb_imgs: list[np.ndarray] = []
        self.depth_imgs: list[np.ndarray] = []
        self.T_world_cam: list[np.ndarray] = []
        self.camera_width: Optional[int] = None
        self.camera_height: Optional[int] = None

        os.makedirs(os.path.join(self.scene_folder, "rgb"), exist_ok=True)
        os.makedirs(os.path.join(self.scene_folder, "depth"), exist_ok=True)
        os.makedirs(os.path.join(self.scene_folder, "meta"), exist_ok=True)

    @property
    def camera_matrix(self) -> np.ndarray:
        if self.color_intrinsics is None:
            raise ValueError("SceneData.color_intrinsics has not been initialized.")
        return _camera_matrix_from_intrinsics(self.color_intrinsics)

    def append(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        pose: np.ndarray,
        detection_overlay: Optional[np.ndarray] = None,
    ) -> int:
        idx = len(self.T_world_cam)
        rgb_path = os.path.join(self.scene_folder, "rgb", f"{idx:04d}.png")
        depth_path = os.path.join(self.scene_folder, "depth", f"{idx:04d}.png")
        meta_path = os.path.join(self.scene_folder, "meta", f"{idx:04d}.mat")

        cv2.imwrite(rgb_path, color)
        depth_mm = (depth * self.factor_depth).astype(np.uint16)
        cv2.imwrite(depth_path, depth_mm)
        if detection_overlay is not None:
            overlay_path = os.path.join(self.scene_folder, "rgb", f"{idx:04d}_detection.png")
            cv2.imwrite(overlay_path, detection_overlay)

        savemat(
            meta_path,
            {
                "intrinsic_matrix": self.camera_matrix,
                "factor_depth": np.array([[self.factor_depth]], dtype=np.float32),
            },
        )
        self.T_world_cam.append(np.asarray(pose, dtype=np.float64))
        return idx

    def save_poses_and_intrinsics(self) -> None:
        np.save(os.path.join(self.scene_folder, "camera_poses.npy"), np.stack(self.T_world_cam))
        np.save(os.path.join(self.scene_folder, "camK.npy"), self.camera_matrix)

    @classmethod
    def load(cls, fpath: str | os.PathLike[str]) -> "SceneData":
        fpath = str(fpath)
        camK = np.load(os.path.join(fpath, "camK.npy"))
        camera_poses = np.load(os.path.join(fpath, "camera_poses.npy"))

        color_intrinsics = {
            "fx": float(camK[0, 0]),
            "fy": float(camK[1, 1]),
            "cx": float(camK[0, 2]),
            "cy": float(camK[1, 2]),
        }

        rgb_paths = sorted(
            os.path.join(fpath, "rgb", name)
            for name in os.listdir(os.path.join(fpath, "rgb"))
            if name.endswith(".png") and not name.endswith("_detection.png")
        )
        depth_paths = sorted(
            os.path.join(fpath, "depth", name)
            for name in os.listdir(os.path.join(fpath, "depth"))
            if name.endswith(".png")
        )
        if len(rgb_paths) != len(depth_paths) or len(rgb_paths) != len(camera_poses):
            raise ValueError("Scene folder has inconsistent numbers of RGB, depth, and pose files.")

        sample_rgb = cv2.imread(rgb_paths[0], cv2.IMREAD_COLOR)
        if sample_rgb is None:
            raise ValueError(f"Failed to load RGB frame: {rgb_paths[0]}")
        height, width = sample_rgb.shape[:2]

        data = cls(scene_folder=fpath)
        data.color_intrinsics = color_intrinsics
        data.camera_width = width
        data.camera_height = height
        data.rgb_imgs = [cv2.imread(path, cv2.IMREAD_COLOR) for path in rgb_paths]
        data.depth_imgs = [
            cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / data.factor_depth
            for path in depth_paths
        ]
        data.T_world_cam = [np.asarray(pose, dtype=np.float64) for pose in camera_poses]
        return data

    def translate_ref_system(self, translation: Sequence[float]) -> None:
        translation = np.asarray(translation, dtype=np.float64)
        for pose in self.T_world_cam:
            pose[:3, 3] -= translation

    def get_pointcloud(
        self,
        crop: Optional[tuple[Sequence[float], Sequence[float]]] = None,
        voxel_length: float = 0.005,
        sdf_trunc: float = 0.02,
    ) -> o3d.geometry.PointCloud:
        if self.color_intrinsics is None:
            raise ValueError("SceneData.color_intrinsics has not been initialized.")
        if self.camera_width is None or self.camera_height is None:
            raise ValueError("SceneData camera resolution has not been initialized.")
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        intr = o3d.camera.PinholeCameraIntrinsic(
            self.camera_width,
            self.camera_height,
            self.color_intrinsics["fx"],
            self.color_intrinsics["fy"],
            self.color_intrinsics["cx"],
            self.color_intrinsics["cy"],
        )

        for rgb, depth, T_world_cam in zip(self.rgb_imgs, self.depth_imgs, self.T_world_cam):
            color_o3d = o3d.geometry.Image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
            depth_o3d = o3d.geometry.Image(depth)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d,
                depth_o3d,
                depth_scale=1.0,
                depth_trunc=3.0,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intr, np.linalg.inv(T_world_cam))

        pcd = volume.extract_point_cloud()

        if crop is not None:
            pcd = crop_pcd(pcd, min_bounds=crop[0], max_bounds=crop[1])

        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.0)
        pcd, _ = pcd.remove_radius_outlier(nb_points=30, radius=0.03)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.04, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(30)
        pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 1.5]))
        return pcd

    def get_debug_camera_frames(self) -> list[o3d.geometry.LineSet]:
        if self.color_intrinsics is None:
            raise ValueError("SceneData.color_intrinsics has not been initialized.")
        if self.camera_width is None or self.camera_height is None:
            raise ValueError("SceneData camera resolution has not been initialized.")
        frames = []
        min_dist = 0.05
        selected_poses: list[np.ndarray] = []

        intr = o3d.camera.PinholeCameraIntrinsic(
            self.camera_width,
            self.camera_height,
            self.color_intrinsics["fx"],
            self.color_intrinsics["fy"],
            self.color_intrinsics["cx"],
            self.color_intrinsics["cy"],
        )

        for pose in self.T_world_cam:
            pose = np.asarray(pose)
            if not selected_poses:
                selected_poses.append(pose)
                continue

            dists = [np.linalg.norm(pose[:3, 3] - prev[:3, 3]) for prev in selected_poses]
            if all(dist > min_dist for dist in dists):
                selected_poses.append(pose)

        for pose in selected_poses:
            frames.append(
                o3d.geometry.LineSet.create_camera_visualization(
                    intrinsic=intr,
                    extrinsic=np.linalg.inv(pose),
                    scale=0.05,
                )
            )
        return frames


class PosedCameraInterface:
    """Capture RGB-D scenes with poses estimated from an AprilTag bundle."""

    PREVIEW_WINDOW_NAME = "Scene Capture"

    def __init__(
        self,
        log_folder: Path,
        bundle_config_path: Path,
        bundle_name: str,
        resolution: tuple[int, int] = (1280, 720),
    ) -> None:
        self.log_folder = Path(log_folder)
        self.bundle_name = bundle_name
        self.bundle_config_path = Path(bundle_config_path)
        self.resolution = resolution
        self.scene_folder = _next_scene_folder(self.log_folder)

        self.camera: Optional[Any] = None
        self.detector: Optional[Any] = None
        self.data_handler: Optional[SceneData] = None

        self.initialize()

    def initialize(self) -> None:
        self.log_folder.mkdir(parents=True, exist_ok=True)
        self.scene_folder.mkdir(parents=True, exist_ok=True)

        self.camera = SceneCamera(resolution=self.resolution,)
        self.detector = AprilTagBundleDetector(
            yaml_path=str(self.bundle_config_path),
            camera_matrix=self.camera.camera_matrix,
        )
        self.data_handler = SceneData(scene_folder=self.scene_folder)
        self.data_handler.color_intrinsics = self.camera.color_intrinsics
        self.data_handler.camera_width = self.camera.width
        self.data_handler.camera_height = self.camera.height

    @property
    def frame_count(self) -> int:
        if self.data_handler is None: return 0
        return len(self.data_handler.T_world_cam)

    def _detect_bundle_pose(
        self,
        color: np.ndarray,
        log_failures: bool = True,
    ) -> tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        list[tuple[int, int]],
    ]:
        if self.detector is None:
            print("Detector is not initialized.")
            return None, None, None, []

        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        bundle_tags = self.detector.bundles.get(self.bundle_name)
        if bundle_tags is None:
            if log_failures:
                print(f"Bundle '{self.bundle_name}' is not defined.")
            return None, None, None, []

        detections = self.detector.detector.detect(gray)
        obj_pts, img_pts, tag_slices = self.detector._collect_points(
            detections,
            bundle_tags,
        )
        if len(tag_slices) < self.detector.min_tags:
            if log_failures:
                print(f"Bundle '{self.bundle_name}' was not detected.")
            return None, obj_pts, img_pts, tag_slices

        T_camera_bundle = self.detector._solve_bundle_pnp(obj_pts, img_pts, tag_slices)
        if T_camera_bundle is None:
            if log_failures:
                print(f"Bundle '{self.bundle_name}' pose solve failed.")
            return None, obj_pts, img_pts, tag_slices

        return T_camera_bundle.as_matrix(), obj_pts, img_pts, tag_slices

    def _draw_reprojection_overlay(
        self,
        image: np.ndarray,
        T_camera_bundle: Optional[np.ndarray],
        obj_pts: Optional[np.ndarray],
        img_pts: Optional[np.ndarray],
        tag_slices: Sequence[tuple[int, int]],
    ) -> None:
        if (
            self.detector is None
            or T_camera_bundle is None
            or obj_pts is None
            or img_pts is None
            or not tag_slices
        ):
            return

        rvec, _ = cv2.Rodrigues(T_camera_bundle[:3, :3])
        tvec = T_camera_bundle[:3, 3].reshape(3, 1)
        reproj_pts, _ = cv2.projectPoints(
            obj_pts,
            rvec,
            tvec,
            self.detector.camera_matrix,
            self.detector.dist_coeffs,
        )
        reproj_pts = reproj_pts.reshape(-1, 2)

        for i0, i1 in tag_slices:
            detected = np.round(img_pts[i0:i1]).astype(np.int32)
            reprojected = np.round(reproj_pts[i0:i1]).astype(np.int32)
            cv2.polylines(
                image,
                [detected.reshape(-1, 1, 2)],
                isClosed=True,
                color=(255, 0, 255),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            cv2.polylines(
                image,
                [reprojected.reshape(-1, 1, 2)],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            for detected_pt, reproj_pt in zip(detected, reprojected):
                cv2.circle(
                    image,
                    tuple(detected_pt),
                    4,
                    (255, 0, 255),
                    -1,
                    lineType=cv2.LINE_AA,
                )
                cv2.circle(
                    image,
                    tuple(reproj_pt),
                    3,
                    (0, 255, 0),
                    -1,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    image,
                    tuple(detected_pt),
                    tuple(reproj_pt),
                    (0, 255, 255),
                    1,
                    lineType=cv2.LINE_AA,
                )

    def _store_capture(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        T_camera_bundle: np.ndarray,
        save_detection: bool = False,
        detection_overlay: Optional[np.ndarray] = None,
    ) -> int:
        if self.data_handler is None:
            raise RuntimeError("Scene data handler is not initialized.")

        T_world_cam = np.linalg.inv(T_camera_bundle)
        if save_detection:
            detection_overlay = np.copy(color) if detection_overlay is None else np.copy(detection_overlay)
        else:
            detection_overlay = None
        frame_index = self.data_handler.append(
            color=np.copy(color),
            depth=np.copy(depth),
            pose=np.copy(T_world_cam),
            detection_overlay=detection_overlay,
        )
        self.data_handler.save_poses_and_intrinsics()
        return frame_index

    def capture(
        self,
        save_detection: bool = False,
    ) -> bool:
        if self.camera is None or self.data_handler is None:
            print("Camera interface is not initialized.")
            return False

        color, depth = self.camera.capture()
        T_camera_bundle, obj_pts, img_pts, tag_slices = self._detect_bundle_pose(color)
        if T_camera_bundle is None:
            print("No valid AprilTag bundle pose in frame.")
            return False

        detection_overlay = None
        if save_detection:
            detection_overlay = color.copy()
            self._draw_reprojection_overlay(
                detection_overlay,
                T_camera_bundle,
                obj_pts,
                img_pts,
                tag_slices,
            )

        frame_index = self._store_capture(
            color=color,
            depth=depth,
            T_camera_bundle=T_camera_bundle,
            save_detection=save_detection,
            detection_overlay=detection_overlay,
        )
        print(f"Captured frame {frame_index:04d} into {self.scene_folder}")
        return True

    def _is_preview_window_visible(self) -> bool:
        try:
            return cv2.getWindowProperty(self.PREVIEW_WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def run_live_capture(
        self,
        save_detection: bool = False,
    ) -> None:
        if self.camera is None or self.data_handler is None:
            print("Camera interface is not initialized.")
            return

        cv2.namedWindow(self.PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.PREVIEW_WINDOW_NAME, 1080, 720)
        preview_has_been_shown = False

        while True:
            if preview_has_been_shown and not self._is_preview_window_visible():
                break

            color, depth = self.camera.capture()
            preview = color.copy()
            T_camera_bundle, obj_pts, img_pts, tag_slices = self._detect_bundle_pose(
                color,
                log_failures=False,
            )
            self._draw_reprojection_overlay(
                preview,
                T_camera_bundle,
                obj_pts,
                img_pts,
                tag_slices,
            )

            status = f"Bundle '{self.bundle_name}': detected" if T_camera_bundle is not None else (
                f"Bundle '{self.bundle_name}': not detected"
            )
            cv2.putText(
                preview,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0) if T_camera_bundle is not None else (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                "Enter: capture  q: quit",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(self.PREVIEW_WINDOW_NAME, preview)
            preview_has_been_shown = True

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key not in (10, 13):
                continue

            if T_camera_bundle is None:
                print("No valid AprilTag bundle pose in frame.")
                continue

            frame_index = self._store_capture(
                color=color,
                depth=depth,
                T_camera_bundle=T_camera_bundle,
                save_detection=save_detection,
                detection_overlay=preview,
            )
            print(f"Captured frame {frame_index:04d} into {self.scene_folder}")

    def finalize(self) -> None:
        try:
            cv2.destroyWindow(self.PREVIEW_WINDOW_NAME)
        except cv2.error:
            pass
        if self.camera is not None:
            self.camera.finalize()
            self.camera = None
        if self.data_handler is not None and self.data_handler.T_world_cam:
            self.data_handler.save_poses_and_intrinsics()

    def __enter__(self) -> "PosedCameraInterface":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finalize()
