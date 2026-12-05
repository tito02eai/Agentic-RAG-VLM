"""Seven-joint Panda kinematics extracted from the archived MJCF model.

This supplemental module reads geometry and joint ranges from XML. Forward
kinematics uses NumPy and inverse kinematics uses bounded SciPy optimization.
It never starts a simulator. The default end frame is attachment_site in the
archived no-hand model. A caller must supply attachment_to_tcp for any different
gripper centre or tool frame, and world_from_base for the actual base placement.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from agentic_rag_vlm.platform.geometry import finite_vector, rigid_transform
from agentic_rag_vlm.platform.kinematics import IkResult, _axis_angle_matrix


ROOT = Path(__file__).resolve().parents[3]
PANDA_MODEL = (
    ROOT / "historical_source/lama-vlm-recovery/worktree"
    / "robot_grasp_rag/assets/franka/panda.xml"
)


def _xml_vector(value, default, size, label):
    return finite_vector([float(v) for v in (value or default).split()], size, label)


def _body_transform(body):
    if any(body.get(key) is not None for key in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("The Panda chain reader expects explicit MJCF quaternions.")
    transform = np.eye(4)
    transform[:3, 3] = _xml_vector(body.get("pos"), "0 0 0", 3, "body position")
    quaternion = _xml_vector(body.get("quat"), "1 0 0 0", 4, "MJCF wxyz quaternion")
    length = np.linalg.norm(quaternion)
    if length < 1e-12:
        raise ValueError("Body quaternion must be nonzero.")
    quaternion = quaternion / length
    vector_norm = np.linalg.norm(quaternion[1:])
    if vector_norm > 1e-12:
        angle = 2 * math.atan2(vector_norm, quaternion[0])
        transform[:3, :3] = _axis_angle_matrix(quaternion[1:], angle)
    return transform


class PandaKinematics:
    """Actual serial-chain FK/IK for the archived Panda attachment frame.

    All joints use radians and all translations use metres. FK returns
    T_world_tcp, with the supplied base transform applied.
    IK accepts position and full orientation in that same world frame. Collision
    or trajectory qualification remains the executor's responsibility.
    """

    def __init__(
        self,
        model_path=None,
        *,
        world_from_base=None,
        attachment_to_tcp=None,
        position_tolerance_m=1e-4,
        orientation_tolerance_rad=1e-3,
        max_iterations=300,
    ):
        self.model_path = Path(model_path or PANDA_MODEL).resolve()
        self.world_from_base = rigid_transform(
            np.eye(4) if world_from_base is None else world_from_base
        ).copy()
        self.attachment_to_tcp = rigid_transform(
            np.eye(4) if attachment_to_tcp is None else attachment_to_tcp
        ).copy()
        tolerances = (position_tolerance_m, orientation_tolerance_rad)
        if not all(math.isfinite(value) and value > 0 for value in tolerances):
            raise ValueError("IK tolerances must be positive finite values.")
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        self.position_tolerance_m = position_tolerance_m
        self.orientation_tolerance_rad = orientation_tolerance_rad
        self.max_iterations = max_iterations
        self._source_bytes = self.model_path.read_bytes()
        model = ET.fromstring(self._source_bytes)
        if model.find("compiler").get("angle", "degree") != "radian":
            raise ValueError("Expected the archived radian-angle Panda model.")
        default_joint = model.find("default/default[@class='panda']/joint")
        if default_joint is None:
            raise ValueError("Missing Panda joint defaults.")
        body = model.find("worldbody/body[@name='link0']")
        if body is None:
            raise ValueError("Missing Panda link0 base.")
        self._base_origin = _body_transform(body)
        self._chain = []
        for number in range(1, 8):
            body = body.find(f"body[@name='link{number}']")
            if body is None:
                raise ValueError(f"Missing Panda link{number}.")
            joint = body.find(f"joint[@name='joint{number}']")
            if joint is None:
                raise ValueError(f"Missing Panda joint{number}.")
            attributes = {**default_joint.attrib, **joint.attrib}
            if attributes.get("type", "hinge") != "hinge":
                raise ValueError("All seven Panda arm joints must be hinge joints.")
            axis = _xml_vector(attributes.get("axis"), "0 0 1", 3, "joint axis")
            if np.linalg.norm(axis) < 1e-12:
                raise ValueError("Joint axis must be nonzero.")
            origin = _xml_vector(attributes.get("pos"), "0 0 0", 3, "joint origin")
            limits = _xml_vector(attributes.get("range"), "", 2, "joint limits")
            if limits[0] >= limits[1]:
                raise ValueError("Panda joint lower limit must be below upper limit.")
            self._chain.append((_body_transform(body), axis, origin, limits))
        attachment = body.find("body[@name='attachment']")
        if attachment is None or attachment.find("site[@name='attachment_site']") is None:
            raise ValueError("Missing attachment_site end frame.")
        self._attachment = _body_transform(attachment)
        site = attachment.find("site[@name='attachment_site']")
        self._attachment = self._attachment @ _body_transform(site)
        self._limits = np.asarray([joint[3] for joint in self._chain])
        key = model.find("keyframe/key[@name='home']")
        if key is None:
            raise ValueError("The archived model needs its explicit home seed.")
        self.home_joints_rad = _xml_vector(key.get("qpos"), "", 7, "home joints")
        if not self.in_limits(self.home_joints_rad):
            raise ValueError("Archived home seed violates the model joint limits.")

    @property
    def joint_limits_rad(self):
        return self._limits.copy()

    @property
    def source_identity(self):
        source = self.model_path.as_posix()
        if self.model_path.is_relative_to(ROOT):
            source = self.model_path.relative_to(ROOT).as_posix()
        return {
            "model_path": source,
            "model_sha256": hashlib.sha256(self._source_bytes).hexdigest(),
            "model_format": "archived MJCF kinematic chain",
            "joint_names": [f"joint{number}" for number in range(1, 8)],
            "joint_limits_rad": self._limits.tolist(),
            "end_frame": "attachment_site plus attachment_to_tcp",
            "world_from_base": self.world_from_base.tolist(),
            "attachment_to_tcp": self.attachment_to_tcp.tolist(),
            "position_tolerance_m": self.position_tolerance_m,
            "orientation_tolerance_rad": self.orientation_tolerance_rad,
            "ik_solver": "scipy.optimize.least_squares with joint-range bounds",
            "max_function_evaluations": self.max_iterations,
            "orientation_residual_weight": .3,
            "joint_units": "radians",
            "translation_units": "metres",
        }

    def in_limits(self, joints_rad):
        joints = finite_vector(joints_rad, 7, "Panda joints")
        return bool(np.all(joints >= self._limits[:, 0]) and np.all(joints <= self._limits[:, 1]))

    def fk(self, joints_rad, *, check_limits=True):
        joints = finite_vector(joints_rad, 7, "Panda joints")
        if check_limits and not self.in_limits(joints):
            raise ValueError("Panda joints violate the archived model limits.")
        transform = self.world_from_base @ self._base_origin
        for angle, (body_origin, axis, joint_origin, _) in zip(joints, self._chain, strict=True):
            rotation = _axis_angle_matrix(axis, float(angle))
            motion = np.eye(4)
            motion[:3, :3] = rotation
            motion[:3, 3] = joint_origin - rotation @ joint_origin
            transform = transform @ body_origin @ motion
        return transform @ self._attachment @ self.attachment_to_tcp

    def ik(self, target_position_m, target_rotation, *, q_init_rad=None):
        """Solve a full pose and independently check FK residuals and limits.

        IkResult.iterations reports the optimizer's function-evaluation count.
        A finite returned vector alone never implies a successful IK solution.
        """
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        position = finite_vector(target_position_m, 3, "target position")
        target = np.eye(4)
        target[:3, :3] = np.asarray(target_rotation, dtype=float)
        target[:3, 3] = position
        target = rigid_transform(target)
        seed = finite_vector(
            self.home_joints_rad if q_init_rad is None else q_init_rad, 7, "IK seed"
        )
        if not self.in_limits(seed):
            raise ValueError("IK seed must be inside the archived Panda joint ranges.")

        def residual(joints):
            pose = self.fk(joints)
            rotation_error = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
            return np.r_[pose[:3, 3] - position, .3 * rotation_error]

        solution = least_squares(
            residual, seed, bounds=(self._limits[:, 0], self._limits[:, 1]),
            max_nfev=self.max_iterations, ftol=1e-10, xtol=1e-10, gtol=1e-10,
        )
        pose = self.fk(solution.x)
        position_error = float(np.linalg.norm(pose[:3, 3] - position))
        orientation_error = float(np.linalg.norm(
            Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
        ))
        within_limits = self.in_limits(solution.x)
        success = (within_limits and position_error <= self.position_tolerance_m
                   and orientation_error <= self.orientation_tolerance_rad)
        return IkResult(
            success, solution.x.copy(), position_error, orientation_error,
            int(solution.nfev), message="" if success else "bounded_ik_residual_exceeds_tolerance",
            within_limits=within_limits,
        )
