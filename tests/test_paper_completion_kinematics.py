"""Numerical Panda model checks; no physics engine or experiment is started."""

from pathlib import Path
import hashlib
import math
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproducibility.iros2026.paper_completion.kinematics import PandaKinematics, PANDA_MODEL


def test_source_identity_and_all_seven_joint_limits():
    model = PandaKinematics()
    identity = model.source_identity
    assert identity["model_sha256"] == hashlib.sha256(PANDA_MODEL.read_bytes()).hexdigest()
    assert identity["joint_names"] == [f"joint{i}" for i in range(1, 8)]
    assert np.allclose(model.joint_limits_rad, [
        [-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973],
        [-3.0718, -.0698], [-2.8973, 2.8973], [-.0175, 3.7525], [-2.8973, 2.8973],
    ])


def test_zero_geometry_anchor_independent_of_ik():
    model = PandaKinematics()
    # Direct geometric sum in the source model at zero joints gives x=.088
    # and z=.333+.316+.384-.107=.926. Zero violates joint4's command range,
    # so disable the limit gate only for this model-coordinate anchor.
    pose = model.fk(np.zeros(7), check_limits=False)
    assert np.allclose(pose[:3, 3], [.088, 0, .926], atol=1e-9)
    c = math.sqrt(.5)
    assert np.allclose(pose[:3, :3], [[-c, -c, 0], [-c, c, 0], [0, 0, -1]], atol=1e-7)
    with pytest.raises(ValueError, match="limits"):
        model.fk(np.zeros(7))


def test_first_joint_rotates_zero_geometry_about_base_z():
    model = PandaKinematics()
    joints = np.zeros(7)
    joints[0] = math.pi / 2
    assert np.allclose(model.fk(joints, check_limits=False)[:3, 3], [0, .088, .926], atol=1e-9)


def test_base_and_tool_frames_are_explicit():
    plain = PandaKinematics()
    base = np.eye(4)
    base[:3, 3] = [.1, -.2, .625]
    tool = np.eye(4)
    tool[2, 3] = .05
    placed = PandaKinematics(world_from_base=base, attachment_to_tcp=tool)
    joints = plain.home_joints_rad
    assert np.allclose(placed.fk(joints), base @ plain.fk(joints) @ tool)
    assert placed.source_identity["attachment_to_tcp"] == tool.tolist()


@pytest.mark.parametrize("offset", [
    [.12, -.08, .09, -.10, .13, -.07, .05],
    [-.18, .15, -.11, .08, -.14, .12, -.09],
    [.2, -.2, .2, -.2, -.15, .2, .1],
])
def test_bounded_full_pose_ik_roundtrip_from_different_seed(offset):
    pytest.importorskip("scipy")
    model = PandaKinematics()
    target_joints = model.home_joints_rad + np.asarray(offset)
    target = model.fk(target_joints)
    result = model.ik(target[:3, 3], target[:3, :3], q_init_rad=model.home_joints_rad)
    assert result.success and result.within_limits
    actual = model.fk(result.joints_rad)
    assert np.linalg.norm(actual[:3, 3] - target[:3, 3]) <= model.position_tolerance_m
    assert np.allclose(actual[:3, :3], target[:3, :3], atol=model.orientation_tolerance_rad)


def test_unreachable_target_has_residual_and_cannot_succeed():
    pytest.importorskip("scipy")
    model = PandaKinematics(max_iterations=80)
    target = model.fk(model.home_joints_rad)
    result = model.ik([4., 0, 4.], target[:3, :3])
    assert not result.success
    assert result.position_error_m > model.position_tolerance_m
    assert result.within_limits


def test_nonconverged_numerical_solution_is_rejected():
    pytest.importorskip("scipy")
    model = PandaKinematics(max_iterations=1)
    target = model.fk(model.home_joints_rad + np.array([.1, .1, 0, -.1, .1, .1, .1]))
    result = model.ik(target[:3, 3], target[:3, :3])
    assert not result.success
    assert result.iterations == 1


@pytest.mark.parametrize("invalid", [[0]*6, [0]*8, [0, 0, 0, -1, 0, float("nan"), 0]])
def test_invalid_joint_vectors_are_rejected(invalid):
    with pytest.raises(ValueError):
        PandaKinematics().fk(invalid)


def test_invalid_seed_and_target_rotation_are_rejected():
    pytest.importorskip("scipy")
    model = PandaKinematics()
    target = model.fk(model.home_joints_rad)
    with pytest.raises(ValueError, match="seed"):
        model.ik(target[:3, 3], target[:3, :3], q_init_rad=np.zeros(7))
    with pytest.raises(ValueError):
        model.ik(target[:3, 3], np.ones((3, 3)))
