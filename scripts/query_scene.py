from __future__ import annotations

import argparse

import open3d as o3d

from scene_scan_tools2.scene_data import SceneData



def main() -> None:
    parser = argparse.ArgumentParser(description="Load a captured scene and visualize the fused point cloud.")
    parser.add_argument("--scene_folder", default="data/scene_0")
    parser.add_argument("--voxel-length", type=float, default=0.005)
    parser.add_argument("--sdf-trunc", type=float, default=0.02)
    parser.add_argument("--write-pointcloud", default=None)
    args = parser.parse_args()

    scene = SceneData.load(args.scene_folder)
    pcd = scene.get_pointcloud(
        voxel_length=args.voxel_length,
        sdf_trunc=args.sdf_trunc,
    )
    if args.write_pointcloud:
        o3d.io.write_point_cloud(args.write_pointcloud, pcd)

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25)
    cameras = scene.get_debug_camera_frames()
    o3d.visualization.draw_geometries([pcd, frame] + cameras)


if __name__ == "__main__":
    main()
