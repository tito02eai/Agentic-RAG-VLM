from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "implementation"))

from agentic_rag_vlm.qwen_adapter import OpenAICompatibleQwenVL


def observation_path(base, value):
    path = (base / value).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Each RGB-D observation must be a file within the manifest directory.")
    with Image.open(path) as image:
        size = image.size
        image.verify()
    return path, size


def main():
    parser = argparse.ArgumentParser(description="Log genuine Qwen3-VL-8B VLM-only proposals for paper task inputs.")
    parser.add_argument("--observations", type=Path, required=True, help="JSON array with task_id, trial_id, origin, rgb and depth paths")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18070/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--max-cases", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost", "::1") or endpoint.username:
        parser.error("Use a loopback service so observation data stays local.")
    if "qwen3-vl-8b" not in args.model.lower():
        parser.error("The paper profile requires Qwen3-VL-8B.")
    if args.max_cases < 1 or (not args.check_inputs and not args.output):
        parser.error("Provide a positive case count and a new output path for model runs.")
    protocol = json.loads((ROOT / "paper_protocol.json").read_text(encoding="utf-8"))
    tasks = {item["id"]: item for item in protocol["tasks"]}
    rows = json.loads(args.observations.read_text(encoding="utf-8"))
    base = args.observations.resolve().parent
    cases = []
    ids = set()
    for row in rows:
        task = tasks[row["task_id"]]
        case = (row["task_id"], row["trial_id"])
        if type(row["trial_id"]) is not int or not 0 <= row["trial_id"] < protocol["evaluation"]["trials_per_task"]:
            raise ValueError(f"Invalid zero-based trial ID for {case}")
        if case in ids:
            raise ValueError(f"Duplicate task/trial observation {case}")
        ids.add(case)
        if row["origin"] not in ("archived", "new_render", "new_capture"):
            raise ValueError(f"Declare the observation origin for {case}")
        rgb, rgb_size = observation_path(base, row["rgb"])
        depth, depth_size = observation_path(base, row["depth"])
        if rgb == depth or rgb_size != depth_size:
            raise ValueError(f"Provide distinct RGB and registered depth files with matching size for {case}")
        cases.append((row, task, rgb, depth))
    if not cases:
        raise ValueError("Provide at least one RGB-D observation pair.")
    print(f"Validated {len(cases)} RGB-D cases covering {len({row['task_id'] for row, _, _, _ in cases})} paper tasks.")
    if args.check_inputs:
        return
    client = OpenAICompatibleQwenVL(args.endpoint, args.model, temperature=0.0)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for row, task, rgb, depth in cases[:args.max_cases]:
            prompt = (
                "Image 1 is RGB and image 2 is the registered depth visualization. "
                f"Task: {task['instruction']} "
                "Plan the next grasp from the supplied observations. "
                "Return one JSON object containing target, contact_pixel_xy, approach_direction, "
                "gripper_width_m, force_n, and grasp_type (power, pinch, or side). "
                "If the target cannot be identified, return a JSON object with a failure reason."
            )
            logs = {
                "evidence_kind": "proposed_action_only",
                "task_id": row["task_id"],
                "trial_id": row["trial_id"],
                "observation_origin": row["origin"],
                "prompt": prompt,
                "inputs": [{"path": path.relative_to(base).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                           for path in (rgb, depth)],
                "requested_model": args.model,
            }
            try:
                result = client.infer([rgb, depth], prompt)
            except (OSError, KeyError, ValueError) as error:
                logs["status"] = "inference_error"
                logs["error"] = str(error)
            else:
                logs["reply"] = result.to_dict()
                if not result.response_model or "qwen3-vl-8b" not in result.response_model.lower():
                    logs["status"] = "unverified_response_model"
                else:
                    logs["status"] = "model_response" if result.parsed is not None else "parse_failed"
            output.write(json.dumps(logs, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
