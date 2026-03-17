# scene_scan_tools2

Utilities for capturing and querying RGB-D scene scans with AprilTag-based camera poses.

## Installation

```bash
git clone https://github.com/giuschio/scene_scan_tools_public
cd scene_scan_tools_public
git submodule update --init --recursive
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e submodules/apriltag_bundle_detector_public
python -m pip install -e submodules/realsense_utils2
python -m pip install -e .
```

## Usage

Example entry points are in [`scripts/`](/home/giulio/Projects/scene_scan_tools_public/scripts):

- [`capture_scene_pictures.py`](/home/giulio/Projects/scene_scan_tools_public/scripts/capture_scene_pictures.py) captures RGB-D frames and estimated poses into a scene folder.
- [`query_scene.py`](/home/giulio/Projects/scene_scan_tools_public/scripts/query_scene.py) shows how to load and query a captured scene.
