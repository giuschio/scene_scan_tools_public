from __future__ import annotations

import argparse

from pathlib import Path
from scene_scan_tools2.scene_data import PosedCameraInterface


def main() -> None:
    parser = argparse.ArgumentParser(description="Show a live RGB preview and capture scene frames on demand.")
    parser.add_argument("--log-folder", default="data")
    parser.add_argument("--bundle-definition", type=Path, default="assets/config_workspace.yaml")
    parser.add_argument("--bundle-name", type=str, default="workspace")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--save-detection", default=True)
    args = parser.parse_args()

    capture = PosedCameraInterface(
        log_folder=args.log_folder,
        bundle_config_path=args.bundle_definition,
        bundle_name=args.bundle_name,
        resolution=(args.width, args.height),
    )

    try:
        capture.run_live_capture(save_detection=args.save_detection)
    finally:
        capture.finalize()


if __name__ == "__main__":
    main()
