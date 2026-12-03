# coding: utf-8
import numpy as np

from jiuwensymbiosis.kinematics.fk import (
    axis_angle_matrix,
    fk_chain,
    rpy_to_matrix,
)
from jiuwensymbiosis.kinematics.urdf_chain import Chain, Joint


def test_rpy_yaw_90deg():
    R = rpy_to_matrix(0.0, 0.0, np.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_axis_angle_z_90deg():
    R = axis_angle_matrix((0.0, 0.0, 1.0), np.pi / 2)
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_fk_single_translation_then_rotation():
    # one fixed translate +1 in x, then a revolute z joint at +90deg
    chain = Chain(
        joints=[
            Joint("fix", "fixed", (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.0),
            Joint("j", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -3.14, 3.14),
        ]
    )
    T = fk_chain(chain, {"j": np.pi / 2})
    assert np.allclose(T[:3, 3], [1.0, 0.0, 0.0], atol=1e-9)
    # j's frame x-axis now points +y in root
    assert np.allclose(T[:3, :3] @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_fk_missing_joint_defaults_zero():
    chain = Chain(
        joints=[
            Joint("j", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -3.14, 3.14),
        ]
    )
    T = fk_chain(chain, {})  # no angle given → 0
    assert np.allclose(T, np.eye(4), atol=1e-9)


def test_prismatic_displacement_moves_the_following_joint():
    # Slide 0.5 m along z, then a link of 0.2 m along the slid frame's x.
    # Dropping the prismatic joint would leave the leaf at z = 0.
    chain = Chain(
        joints=[
            Joint("slide", "prismatic", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 2.0), 0.0, 1.0),
            Joint("spin", "revolute", (0.2, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -3.14, 3.14),
        ]
    )
    T = fk_chain(chain, {"slide": 0.5, "spin": np.pi / 2})
    assert np.allclose(T[:3, 3], [0.2, 0.0, 0.5], atol=1e-9)
    assert np.allclose(T[:3, :3] @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_prismatic_zero_matches_a_fixed_joint():
    chain = Chain(
        joints=[
            Joint("slide", "prismatic", (0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, 1.0),
        ]
    )
    assert np.allclose(fk_chain(chain, {"slide": 0.0}), fk_chain(chain, {}), atol=1e-9)
    assert np.allclose(fk_chain(chain, {})[:3, 3], [0.1, 0.0, 0.0], atol=1e-9)
