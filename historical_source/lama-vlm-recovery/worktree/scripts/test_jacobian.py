import os
import sys
import numpy as np

import functools
import torch
original_torch_load = torch.load
torch.load = functools.partial(original_torch_load, weights_only=False)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'LIBERO')))
os.environ["LIBERO_CONFIG_PATH"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".libero")
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"

from libero.libero.envs import OffScreenRenderEnv
from libero.libero.benchmark import get_benchmark
from libero.libero import get_libero_path

benchmark = get_benchmark("libero_spatial")(0)
task = benchmark.get_task(0)
init_states = benchmark.get_task_init_states(0)
from robosuite.controllers import load_controller_config
controller_config = load_controller_config(default_controller="JOINT_VELOCITY")
env_args = {
    "bddl_file_name": os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
    "camera_heights": 256,
    "camera_widths": 256,
    "controller_configs": controller_config
}
env = OffScreenRenderEnv(**env_args)
env.seed(42)
env.reset()
print(f"Action spec: {env.env.action_spec}")

robot = env.env.robots[0]
print(f"Robot DoF: {robot.dof}")

# Let's see if we can get the Jacobian
try:
    J_pos = robot._calculate_jacobian() # Not sure if this exists
    print(f"Jacobian shape: {J_pos.shape}")
except Exception as e:
    print(f"Error getting Jacobian: {e}")

try:
    import mujoco
    # robosuite uses mujoco-py or mujoco?
    # libero uses mujoco-py usually.
    site_id = env.env.sim.model.site_name2id(robot.eef_site_name)
    J_pos = env.env.sim.data.get_site_jacp(robot.eef_site_name)
    J_rot = env.env.sim.data.get_site_jacr(robot.eef_site_name)
    print(f"J_pos shape: {J_pos.shape}, J_rot shape: {J_rot.shape}")
    
    # joint velocities
    qvel = np.array([-0.01, 0.05, -0.05, 0.02, -0.10, 0.01, -0.30])
    # The Jacobian from mujoco is (3, nv), but the robot has 7 joints.
    # We need to extract the columns corresponding to the robot joints.
    joint_indices = robot._ref_joint_vel_indexes
    print(f"Joint indices: {joint_indices}")
    
    J_pos_robot = J_pos.reshape(3, -1)[:, joint_indices]
    J_rot_robot = J_rot.reshape(3, -1)[:, joint_indices]
    
    cart_vel_pos = J_pos_robot @ qvel
    cart_vel_rot = J_rot_robot @ qvel
    print(f"Cartesian Pos Vel: {cart_vel_pos}")
    print(f"Cartesian Rot Vel: {cart_vel_rot}")
except Exception as e:
    print(f"Error with mujoco-py jacobian: {e}")
