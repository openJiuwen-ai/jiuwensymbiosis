# coding: utf-8
import numpy as np
import pytest

from jiuwensymbiosis.kinematics.fk import (
    axis_angle_matrix,
    fk_chain,
    rpy_to_matrix,
)
from jiuwensymbiosis.kinematics.urdf_chain import Chain, Joint, parse_chain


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
    origin_xyz, origin_rpy = (0.1, 0.0, 0.0), (0.0, 0.0, 0.0)
    sliding = Chain(
        joints=[
            Joint("slide", "prismatic", origin_xyz, origin_rpy, (1.0, 0.0, 0.0), 0.0, 1.0),
        ]
    )
    locked = Chain(
        joints=[
            Joint("lock", "fixed", origin_xyz, origin_rpy, (1.0, 0.0, 0.0), 0.0, 0.0),
        ]
    )
    assert np.allclose(fk_chain(sliding, {"slide": 0.0}), fk_chain(locked, {}), atol=1e-9)
    assert np.allclose(fk_chain(sliding, {})[:3, 3], [0.1, 0.0, 0.0], atol=1e-9)


def test_prismatic_motion_is_applied_in_the_joint_frame():
    # origin yaw turns joint-frame +x into root +y. A parent-frame translation
    # would instead move (0.5, 0, 0).
    chain = Chain(
        joints=[
            Joint("slide", "prismatic", (0.0, 0.0, 0.0), (0.0, 0.0, np.pi / 2), (1.0, 0.0, 0.0), 0.0, 1.0),
        ]
    )
    T = fk_chain(chain, {"slide": 0.5})
    assert np.allclose(T[:3, 3], [0.0, 0.5, 0.0], atol=1e-9)


def test_omitted_prismatic_axis_defaults_to_x_through_parse_chain(tmp_path):
    urdf = tmp_path / "slide.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
<robot name="slide">
  <link name="base"/>
  <link name="leaf"/>
  <joint name="slide" type="prismatic">
    <parent link="base"/>
    <child link="leaf"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    chain = parse_chain(str(urdf), "base", "leaf")
    assert chain.joints[0].axis == (1.0, 0.0, 0.0)
    T = fk_chain(chain, {"slide": 0.5})
    assert np.allclose(T[:3, 3], [0.5, 0.0, 0.0], atol=1e-9)


def test_invalid_joint_value_names_the_joint():
    chain = Chain(
        joints=[
            Joint("slide", "prismatic", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0, 1.0),
        ]
    )
    with pytest.raises(ValueError, match="slide"):
        fk_chain(chain, {"slide": object()})
