from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from agentic_rag_vlm.qwen_adapter import OpenAICompatibleQwenVL
from reproducibility.iros2026.qwen_evaluation import evaluate_reply, file_hash, prepare_evaluation


def observation_path(base, value):
    path = (base / value).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Each RGB-D observation must be a file within the manifest directory.")
    with Image.open(path) as image:
        size = image.size
        image.verify()
    return path, size


def logged_reply(result):
    """Keep original text even when the model returns non-finite action JSON."""
    record = result.to_dict()
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError):
        record["parsed"] = None
        record["usage"] = {}
        record["parse_error"] = "Response metadata or parsed JSON contains non-finite or unsupported values."
        return record, False
    return record, True


def main():
    parser = argparse.ArgumentParser(description="Log genuine Qwen3-VL-8B VLM-only proposals for paper task inputs.")
    parser.add_argument("--observations", type=Path, required=True, help="JSON array with task_id, trial_id, origin, rgb and depth paths")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18070/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--max-cases", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="Score SG/IT single-grasp replies using calibrated metric depth and an explicit analytical scene")
    args = parser.parse_args()
    endpoint = urlsplit(args.endpoint)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username:
        parser.error("Provide an HTTP(S) model-service endpoint without embedded credentials.")
    if "qwen3-vl-8b" not in args.model.lower():
        parser.error("The paper profile requires Qwen3-VL-8B.")
    if args.max_cases < 1 or (not args.check_inputs and not args.output):
        parser.error("Provide a positive case count and a new output path for model runs.")
    protocol = json.loads((ROOT / "paper_protocol.json").read_text(encoding="utf-8"))
    tasks = {item["id"]: item for item in protocol["tasks"]}
    rows = json.loads(args.observations.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("The observation manifest must be a JSON array.")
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
        evaluation = prepare_evaluation(row, base, rgb_size, task) if args.evaluate else None
        cases.append((row, task, rgb, depth, evaluation))
    if not cases:
        raise ValueError("Provide at least one RGB-D observation pair.")
    print(f"Validated {len(cases)} RGB-D cases covering {len({case[0]['task_id'] for case in cases})} paper tasks.")
    if args.check_inputs:
        return
    client = OpenAICompatibleQwenVL(args.endpoint, args.model, temperature=0.0)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        counters = {"attempted_cases": 0, "executed_cases": 0, "successful_cases": 0,
                    "wrong_target_cases": 0, "invalid_action_cases": 0, "service_or_identity_errors": 0}
        for row, task, rgb, depth, evaluation in cases[:args.max_cases]:
            with Image.open(rgb) as image:
                width, height = image.size
            prompt = (
                "Image 1 is RGB and image 2 is the registered depth visualization. "
                f"Task: {task['instruction']} "
                "Plan the next grasp from the supplied observations. "
                f"The original RGB image is {width} pixels wide and {height} pixels high. "
                "Return one JSON object containing target, contact_pixel_xy, approach_direction, "
                "gripper_width_m, force_n, and grasp_type (power, pinch, or side). "
                "contact_pixel_xy must use original RGB pixel coordinates with x right and y down, "
                "not coordinates normalized to 0..1000. "
                "If the target cannot be identified, return a JSON object with a failure reason."
            )
            if evaluation is not None:
                prompt += (
                    " approach_direction must be a unit vector in the robot world frame. "
                    "The camera uses OpenCV axes (x right, y down, z forward). "
                    f"Its camera-to-world transform is {evaluation.camera_to_world.tolist()}."
                )
            logs = {
                "evidence_kind": "new_model_analytical_reconstruction" if args.evaluate else "proposed_action_only",
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "task_id": row["task_id"],
                "trial_id": row["trial_id"],
                "observation_origin": row["origin"],
                "prompt": prompt,
                "inputs": [{"path": path.relative_to(base).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                           for path in (rgb, depth)],
                "requested_model": args.model,
                "manifest_sha256": file_hash(args.observations),
                "protocol_sha256": file_hash(ROOT / "paper_protocol.json"),
                "runner_sha256": file_hash(Path(__file__)),
            }
            if evaluation is not None:
                logs["evaluation_input"] = evaluation.provenance()
            counters["attempted_cases"] += 1
            try:
                result = client.infer([rgb, depth], prompt)
            except (OSError, KeyError, ValueError) as error:
                logs["status"] = "inference_error"
                logs["error"] = str(error)
                counters["service_or_identity_errors"] += 1
            else:
                logs["reply"], finite_reply = logged_reply(result)
                if not isinstance(result.response_model, str) or "qwen3-vl-8b" not in result.response_model.lower():
                    logs["status"] = "unverified_response_model"
                    counters["service_or_identity_errors"] += 1
                elif not finite_reply:
                    logs["status"] = "invalid_model_action"
                    logs["evaluation_error"] = logs["reply"]["parse_error"]
                    counters["invalid_action_cases"] += 1
                else:
                    logs["status"] = "model_response" if result.parsed is not None else "parse_failed"
                    if evaluation is not None:
                        try:
                            logs["evaluation"] = evaluate_reply(result, evaluation)
                        except (KeyError, TypeError, ValueError) as error:
                            logs["status"] = "invalid_model_action"
                            logs["evaluation_error"] = str(error)
                            counters["invalid_action_cases"] += 1
                        else:
                            assessed = logs["evaluation"]
                            counters["executed_cases"] += int(assessed["status"] == "evaluated")
                            counters["wrong_target_cases"] += int(assessed["status"] == "target_mismatch")
                            counters["successful_cases"] += int(assessed["success"])
            output.write(json.dumps(logs, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
        if args.evaluate:
            # Counts expose missing executions without deriving a selectively filtered success rate.
            output.write(json.dumps({"record_type": "run_summary", "scope": "new SG/IT snapshot reconstruction",
                                     **counters}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
