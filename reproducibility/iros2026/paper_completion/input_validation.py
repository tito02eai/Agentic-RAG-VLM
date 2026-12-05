"""Read-only validation for declared future runs, without importing adapters.

Relative paths are resolved against the repository root. The returned mapping
is an effective configuration, not an experiment receipt: no environment,
model, or robot operation is performed here. In particular, a matching store
digest establishes file identity, not its historical provenance or contents.
"""
from __future__ import annotations

import hashlib
import json
import keyword
import math
from pathlib import Path
import re
from urllib.parse import parse_qsl, urlsplit


REPO_ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "paper_protocol.json"
PROTECTED_RELATIVE_PATHS = (
    "historical_source",
    "paper",
    "results",
    "reproducibility/thesis-review-20261204",
    "reproducibility/iros2026/recovered_inputs_20261205",
)
PROFILES = (
    "Full", "w/o Recovery", "w/o Episodic Memory", "w/o Scene Graph",
    "Heuristic", "w/o HAA-RAG", "VLM-Only",
)
OBSERVATION_ORIGINS = frozenset({"archived", "new_render", "new_capture", "software_test"})
STORE_PROFILES = frozenset(set(PROFILES) - {"Heuristic", "VLM-Only"})
_SECRET_KEYS = frozenset({
    "apikey", "password", "passwd", "secret", "clientsecret", "token",
    "accesstoken", "refreshtoken", "authtoken", "bearertoken", "authorization",
    "privatekey", "credentials", "credential", "cookie", "sessiontoken",
})


def normalize_profile(profile: str) -> str:
    """Canonical paper names and explicit aliases shared with planning."""
    if not isinstance(profile, str):
        raise ValueError("profile must be a string")
    key = re.sub(r"[\s_-]+", "", profile).casefold()
    aliases = {re.sub(r"[\s_-]+", "", value).casefold(): value for value in PROFILES}
    aliases.update({
        "w/oreflection": "w/o Recovery",
        "w/omemory": "w/o Episodic Memory",
        "norecovery": "w/o Recovery",
        "nomemory": "w/o Episodic Memory",
        "noscenegraph": "w/o Scene Graph",
        "norag": "w/o HAA-RAG",
    })
    if key not in aliases:
        raise ValueError("profile must name one of the seven paper configurations")
    return aliases[key]


def _nonempty_string(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


def _path(value, field: str) -> Path:
    value = _nonempty_string(value, field)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"{field} must resolve to a valid filesystem path") from exc


def _is_within(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _output_path(value) -> Path:
    # Keep the lexical spelling as well: a junction cannot be used to route
    # output into a protected archive, nor can an archive junction route out.
    raw = Path(_nonempty_string(value, "output")).expanduser()
    if not raw.is_absolute():
        raw = REPO_ROOT / raw
    resolved = _path(value, "output")
    for relative in PROTECTED_RELATIVE_PATHS:
        protected = REPO_ROOT / relative
        if (_is_within(resolved, protected.resolve())
                or _is_within(raw.absolute(), protected.absolute())):
            raise ValueError("output must not be inside a protected historical directory")
    if raw.exists() or raw.is_symlink() or resolved.exists():
        raise ValueError("output must be a new, nonexistent file")
    if any(parent.exists() and not parent.is_dir() for parent in resolved.parents):
        raise ValueError("output has an existing parent that is not a directory")
    return resolved


def _identifier(value: str) -> bool:
    return value.isidentifier() and not keyword.iskeyword(value)


def _adapter(value) -> str:
    value = _nonempty_string(value, "adapter")
    if value.count(":") != 1:
        raise ValueError("adapter must be module:factory with legal Python identifiers")
    module, factory = value.split(":")
    if not all(_identifier(part) for part in module.split(".")) or not _identifier(factory):
        raise ValueError("adapter must be module:factory with legal Python identifiers")
    return value


def _secret_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.casefold())
    return normalized in _SECRET_KEYS or normalized.endswith(("apikey", "password", "accesstoken", "clientsecret"))


def _json_config(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("adapter_config must be a JSON object")
    try:
        # Reject tuples, non-string keys and arbitrary objects instead of
        # letting the JSON encoder silently reinterpret configuration values.
        def check(item):
            if item is None or type(item) in (str, bool, int):
                return
            if type(item) is float:
                if not math.isfinite(item):
                    raise ValueError("adapter_config numbers must be finite")
                return
            if type(item) is list:
                for element in item:
                    check(element)
                return
            if type(item) is dict:
                for key, element in item.items():
                    if not isinstance(key, str):
                        raise ValueError("adapter_config keys must be strings")
                    if _secret_key(key):
                        raise ValueError("adapter_config must use environment references instead of literal credentials")
                    if key.casefold().endswith("_env"):
                        if not isinstance(element, str) or not _identifier(element):
                            raise ValueError("adapter_config environment references must name an environment variable")
                    check(element)
                return
            raise ValueError("adapter_config must contain only JSON values")

        # Detect cycles before recursive validation, and return an independent
        # JSON copy so callers cannot mutate an already validated input object.
        copied = json.loads(json.dumps(value, allow_nan=False))
        check(value)
        return copied
    except (TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("adapter_config must contain finite, acyclic JSON values") from exc


def _endpoint(value) -> str:
    value = _nonempty_string(value, "endpoint")
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError as exc:
        raise ValueError("endpoint must be a valid HTTP(S) URL") from exc
    if url.scheme.casefold() not in {"http", "https"} or not url.hostname:
        raise ValueError("endpoint must be a valid HTTP(S) URL")
    if url.username is not None or url.password is not None:
        raise ValueError("endpoint must not contain userinfo credentials")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("endpoint port must be between 1 and 65535")
    if any(_secret_key(key) for key, _ in parse_qsl(url.query, keep_blank_values=True)):
        raise ValueError("endpoint must not contain credential query parameters")
    if url.fragment or any(character.isspace() for character in value):
        raise ValueError("endpoint must not contain fragments or whitespace")
    return value


def _rigid_transform(value, field: str) -> list[list[float]]:
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(not isinstance(row, (list, tuple)) or len(row) != 4 for row in value)):
        raise ValueError(f"{field} must be a finite rigid 4x4 matrix")
    try:
        finite_numbers = all(type(item) in (int, float) and math.isfinite(item) for row in value for item in row)
    except OverflowError:
        finite_numbers = False
    if not finite_numbers:
        raise ValueError(f"{field} must be a finite rigid 4x4 matrix")
    matrix = [[float(item) for item in row] for row in value]
    tolerance = 1e-6
    if any(abs(matrix[3][index] - expected) > tolerance for index, expected in enumerate((0, 0, 0, 1))):
        raise ValueError(f"{field} must have homogeneous last row [0,0,0,1]")
    for left in range(3):
        for right in range(3):
            product = sum(matrix[row][left] * matrix[row][right] for row in range(3))
            if abs(product - int(left == right)) > tolerance:
                raise ValueError(f"{field} rotation must be orthonormal")
    rotation = matrix
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(determinant - 1.) > tolerance:
        raise ValueError(f"{field} rotation must have determinant +1")
    return matrix


def validate_run_config(config: dict) -> dict:
    """Validate and normalize a future-run declaration, using read-only I/O.

    Raises ValueError for invalid fields. Five Full/ablation profiles require
    the same fingerprinted store, including w/o HAA-RAG whose retrieval is
    disabled later. VLM-Only and Heuristic reject store fields. All profiles
    other than Heuristic require an explicitly named Qwen3-VL-8B service.
    Secrets must be supplied by environment references in adapter_config;
    this function never reads those variables or imports the adapter.
    """
    if not isinstance(config, dict):
        raise ValueError("run configuration must be a dict")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("schema_version must be integer 1")
    with PROTOCOL_PATH.open(encoding="utf-8") as stream:
        protocol = json.load(stream)
    task_id = _nonempty_string(config.get("task_id"), "task_id")
    if task_id not in {task["id"] for task in protocol["tasks"]}:
        raise ValueError("task_id must name a task in paper_protocol.json")
    profile = normalize_profile(config.get("profile"))
    if profile not in protocol["evaluation"]["formal_configurations"]:
        raise ValueError("profile is not declared in paper_protocol.json")
    seed = config.get("seed")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be a uint32 integer")
    origin = config.get("observation_origin")
    if not isinstance(origin, str) or origin not in OBSERVATION_ORIGINS:
        raise ValueError("observation_origin must be archived, new_render, new_capture or software_test")
    warmup = config.get("warmup", False)
    if type(warmup) is not bool:
        raise ValueError("warmup must be a boolean")
    robot = config.get("robot")
    if not isinstance(robot, dict):
        raise ValueError("robot must declare world_from_base, attachment_to_tcp and tcp_source")
    effective = {
        "schema_version": 1, "task_id": task_id, "profile": profile, "seed": seed,
        "observation_origin": origin, "adapter": _adapter(config.get("adapter")),
        "adapter_config": _json_config(config.get("adapter_config", {})),
        "output": str(_output_path(config.get("output"))), "warmup": warmup,
        "robot": {
            "world_from_base": _rigid_transform(robot.get("world_from_base"), "robot.world_from_base"),
            "attachment_to_tcp": _rigid_transform(robot.get("attachment_to_tcp"), "robot.attachment_to_tcp"),
            "tcp_source": _nonempty_string(robot.get("tcp_source"), "robot.tcp_source"),
        },
    }
    if profile != "Heuristic" or "model" in config or "endpoint" in config:
        model = _nonempty_string(config.get("model"), "model")
        if not re.fullmatch(r"(?:Qwen/)?Qwen3-VL-8B(?:-(?:Instruct|Thinking))?", model, flags=re.IGNORECASE):
            raise ValueError("model must explicitly identify Qwen3-VL-8B")
        effective.update(model=model, endpoint=_endpoint(config.get("endpoint")))
    store_fields = ("experience_store", "experience_store_origin", "experience_store_sha256")
    if profile in STORE_PROFILES:
        store = _path(config.get("experience_store"), "experience_store")
        if not store.is_file():
            raise ValueError("experience_store must be an existing file")
        store_origin = _nonempty_string(config.get("experience_store_origin"), "experience_store_origin")
        declared_sha = _nonempty_string(config.get("experience_store_sha256"), "experience_store_sha256").casefold()
        if not re.fullmatch(r"[0-9a-f]{64}", declared_sha):
            raise ValueError("experience_store_sha256 must be a SHA-256 hex digest")
        digest = hashlib.sha256()
        with store.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != declared_sha:
            raise ValueError("experience_store_sha256 does not match the existing file")
        effective.update(experience_store=str(store), experience_store_origin=store_origin,
                         experience_store_sha256=declared_sha)
    elif any(field in config for field in store_fields):
        raise ValueError("VLM-Only and Heuristic must not declare an experience store")
    # Whitelist above deliberately does not echo arbitrary top-level fields,
    # such as a caller's accidental literal API key, into run receipts.
    json.dumps(effective, allow_nan=False)
    return effective
