import os
import sys
import numpy as np

# Fix for PyTorch 2.6+ loading numpy arrays in LIBERO
import functools
import torch
original_torch_load = torch.load
torch.load = functools.partial(original_torch_load, weights_only=False)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'LIBERO')))
os.environ["LIBERO_CONFIG_PATH"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".libero")
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import yaml
config_path = os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml")
if os.path.exists(config_path):
    with open(config_path, "r") as f:
        libero_config = yaml.safe_load(f)
    if libero_config and "datasets" in libero_config:
        os.environ["DATASETS_PATH"] = libero_config["datasets"]

from libero.libero.envs import OffScreenRenderEnv
from libero.libero.benchmark import get_benchmark
from libero.libero import get_libero_path
from robot_grasp_rag.vla_model.pi0_executor import Pi0VLAExecutor

print("Initializing...")
benchmark = get_benchmark("libero_spatial")(0)
task = benchmark.get_task(0)
init_states = benchmark.get_task_init_states(0)
env_args = {
    "bddl_file_name": os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
    "camera_heights": 256,
    "camera_widths": 256
}
env = OffScreenRenderEnv(**env_args)
env.seed(42)
env.reset()
env.set_init_state(init_states[0])

executor = Pi0VLAExecutor()

obs = env._last_obs if hasattr(env, '_last_obs') else env.env._get_observations()
img = obs["agentview_image"]
instruction = "pick up the black bowl"
print(f"Instruction: {instruction}")

action_chunks = executor.compute_action_chunk(img, instruction)
print(f"Action chunks shape: {action_chunks.shape}")
print("First 5 actions:")
print(action_chunks[:5])
print("Last 5 actions:")
print(action_chunks[-5:])
