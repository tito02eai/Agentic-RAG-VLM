"""Validate supplemental inputs offline, or explicitly run a future trial."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-config", action="store_true", help="Read-only validation; never imports the adapter or calls a model")
    mode.add_argument("--run", action="store_true", help="Explicitly allow one NEW model/executor trial")
    args = parser.parse_args(argv)
    from reproducibility.iros2026.paper_completion.input_validation import validate_run_config

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("output", "experience_store"):
        if isinstance(config.get(key), str):
            config[key] = str((config_path.parent / config[key]).resolve())
    config = validate_run_config(config)
    if args.check_config:
        print(json.dumps({"status": "configuration_valid", "model_called": False,
                          "adapter_imported": False, "experiment_executed": False,
                          "effective_config": config}, ensure_ascii=False, indent=2))
        return 0

    # Runtime-only imports are deliberately after the read-only mode exits.
    from agentic_rag_vlm.experience import ExperienceStore
    from agentic_rag_vlm.qwen_adapter import OpenAICompatibleQwenVL
    from reproducibility.iros2026.paper_completion.kinematics import PandaKinematics
    from reproducibility.iros2026.paper_completion.planning import make_pipeline
    from reproducibility.iros2026.paper_completion.runner import TimedClient, run_trial
    from reproducibility.iros2026.paper_completion.timing import PhaseTimer

    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    # Never clobber a result, even when a previous setup failed.
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        record = {"evidence_kind": "new_paper_protocol_trial", "status": "setup_error",
                  "config": config, "task_success": None}
        try:
            module_name, factory_name = config["adapter"].split(":")
            factory = getattr(importlib.import_module(module_name), factory_name)
            adapter_config = dict(config["adapter_config"])
            if "seed" in adapter_config and adapter_config["seed"] != config["seed"]:
                raise ValueError("The adapter seed must match the declared trial seed.")
            adapter_config["seed"] = config["seed"]
            adapter = factory(adapter_config)
            robot = config["robot"]
            kinematics = PandaKinematics(world_from_base=robot["world_from_base"],
                                         attachment_to_tcp=robot["attachment_to_tcp"])
            store = ExperienceStore.load(Path(config["experience_store"])) if "experience_store" in config else None
            timer = PhaseTimer(warmup=config["warmup"])
            client = None
            if config["profile"] != "Heuristic":
                client = TimedClient(OpenAICompatibleQwenVL(config["endpoint"], config["model"]), timer)
            pipeline = make_pipeline(config["profile"], store=store, client=client,
                                     seed=config["seed"], path_validator=getattr(adapter, "path_validator", None))
            record = run_trial(config, pipeline, adapter, kinematics, timer=timer)
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
        record["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["config_file"] = str(config_path)
        stream.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Saved {record['status']} record to {output}")
    return 0 if record["status"] == "evaluated" else 1


if __name__ == "__main__":
    raise SystemExit(main())
