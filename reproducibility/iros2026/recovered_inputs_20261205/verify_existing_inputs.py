"""Verify recovered input files and saved retrieval records without running models."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from archive_integrity import read_verified


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_rgbd():
    index = read_json(HERE / "rgbd_sample_index.json")
    files = {name: HERE / value["path"] for name, value in index["files"].items()}
    for name, path in files.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != index["files"][name]["sha256"]:
            raise ValueError(f"RGB-D sample source changed: {name}")
    with Image.open(files["rgb"]) as image:
        rgb = np.asarray(image)
    depth = np.load(files["metric_depth"], allow_pickle=False)
    if depth.shape != rgb.shape[:2] or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("RGB-D sample dimensions or metric depth are invalid.")
    camera = index["camera"]
    intrinsics = np.asarray(camera["intrinsics"])
    transform = np.asarray(camera["camera_to_world"])
    saved_camera = read_json(files["calibration"])["cameras"]["top"]
    if not (np.array_equal(intrinsics, saved_camera["K"])
            and np.array_equal(transform, saved_camera["T_base_camera"]["right"])):
        raise ValueError("Indexed calibration differs from the saved configuration.")
    candidates = read_json(files["result"])["receipts"][0]["payload"]["receipt"]["rgbd_candidates"]
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    masks = [
        (red > 100) & (red > green * 1.8) & (red > blue * 1.8),
        (green > 70) & (green > red * 1.7) & (green > blue * 1.4),
        (red > 100) & (green > 90) & (blue < np.minimum(red, green) * .55),
        (red > 90) & (blue > 80) & (green < np.minimum(red, blue) * .5),
    ]
    for candidate, mask in zip(candidates, masks, strict=True):
        x0, y0, x1, y1 = candidate["bbox_xyxy"]
        region = mask[y0:y1, x0:x1] & (depth[y0:y1, x0:x1] > .05) & (depth[y0:y1, x0:x1] < 2)
        rows, columns = np.where(region)
        rows, columns = rows + y0, columns + x0
        if len(rows) != candidate["visible_pixel_count"]:
            raise ValueError("RGB-D foreground mask differs from the recorded candidate.")
        z = depth[rows, columns]
        points = np.column_stack(((columns - intrinsics[0, 2]) * z / intrinsics[0, 0],
                                  (rows - intrinsics[1, 2]) * z / intrinsics[1, 1], z))
        world = points @ transform[:3, :3].T + transform[:3, 3]
        if not np.allclose(np.median(world, axis=0), candidate["top_xyz_m"], atol=1e-9, rtol=0):
            raise ValueError("RGB-D calibration does not reproduce the recorded world geometry.")
    print("Saved RGB, metric depth and calibration matched all 4 recorded candidate positions.")


def verify_paired_inputs():
    index = read_json(HERE / "paired_selected_input_index.json")
    directory = HERE / "later_source/paper/published_experiments/rebuild_system/evidence/paired_v1"
    observations = read_json(directory / "observations.json")
    model = read_json(directory / "vlm.json")
    for record in index["records"]:
        identity = record["observation_id"]
        observation = observations[identity]
        for key, hash_key in (("image", "image_sha256"), ("crop", "crop_sha256")):
            digest = hashlib.sha256((HERE / record[key]).read_bytes()).hexdigest()
            if digest != record[hash_key] or digest != observation[hash_key]:
                raise ValueError("Selected paired image differs from its observation record.")
        proposals = model["rows"][identity]
        if set(proposals) != {"bare", "graph", "rag", "both"}:
            raise ValueError("Selected observation is missing a recorded model condition.")
        for proposal in proposals.values():
            scores = proposal["scores"]
            if (proposal["image_sha256"] != observation["image_sha256"]
                    or len(scores) != 4 or not all(math.isfinite(value) for value in scores)
                    or proposal["choice"] != scores.index(max(scores))):
                raise ValueError("Selected model proposal does not bind to its input and scores.")
    print(f"Selected RGB/crop/model bindings verified: {len(index['records'])}.")


def main():
    checked = 0
    for manifest_path in sorted(HERE.glob("*source_manifest.json")):
        manifest = read_json(manifest_path)
        for item in manifest["files"]:
            path = (HERE / item["path"]).resolve()
            if not path.is_relative_to(HERE):
                raise ValueError("Manifest path is outside the recovered-input directory.")
            data = path.read_bytes()
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Recovered bytes differ: {item['path']}")
            checked += 1

    index = read_json(HERE / "january_visual_experience_index.json")
    source = index["source_export"]
    exported = json.loads(read_verified(ROOT / source["path"], source["sha256"]))
    for record in index["records"]:
        image = ROOT / record["image"]
        if hashlib.sha256(image.read_bytes()).hexdigest() != record["image_sha256"]:
            raise ValueError(f"Historical image changed: {record['experience_id']}")
        value = exported
        for key in record["source_export_record_pointer"].strip("/").split("/"):
            value = value[int(key)] if isinstance(value, list) else value[key]
        vector = json.loads(value["metadata"]["visual_embedding"])
        if value["id"] != record["experience_id"] or len(vector) != 768:
            raise ValueError("Historical image and visual vector have inconsistent identities.")
        if not all(math.isfinite(number) for number in vector):
            raise ValueError("Historical visual vector contains a non-finite value.")
        if abs(math.sqrt(sum(number * number for number in vector)) - 1) > 1e-5:
            raise ValueError("Historical visual vector is not a unit vector.")

    cameras = read_json(HERE / "historical_camera_sources.json")
    for candidate in cameras["candidates"]:
        read_verified(ROOT / candidate["source"], candidate["sha256"])
    verify_rgbd()
    verify_paired_inputs()

    experiments = HERE / "later_source/paper/published_experiments"
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT))
    commands = [
        [str(experiments / "rebuild_retrieval/verify_portable.py"),
         str(experiments / "rebuild_retrieval/evidence/panda_proxy_full")],
        [str(experiments / "rebuild_system/retrieval116.py"), "verify",
         str(experiments / "rebuild_system/evidence/retrieval_116")],
    ]
    for arguments in commands:
        subprocess.run([sys.executable, "-B", *arguments], env=environment, check=True)
    print(f"Recovered file hashes verified: {checked}.")
    print("12 historical image/experience/vector bindings and 2 camera source files verified.")
    print("Saved records checked. Models and simulators were not started.")


if __name__ == "__main__":
    main()
