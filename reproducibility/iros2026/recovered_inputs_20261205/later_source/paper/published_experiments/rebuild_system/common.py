import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / "rebuild_retrieval"
BANK = OLD / "evidence/panda_proxy_full"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD))

def read(path):
    return json.loads(path.read_text())

def save(path, data):
    with path.open("x") as fp:
        json.dump(data, fp, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        fp.write("\n")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

C = read(HERE / "protocol.json")
P = read(OLD / "protocol.json")
OBJECTS = {x["id"]: x for x in P["objects"]}
OBJECTS["puck"] = dict(OBJECTS["wood_cube"], id="puck", category="puck", superclass="sports_disk",
                       shape="cylinder", xyz_cm=[6,6,2], mass_kg=.085)
