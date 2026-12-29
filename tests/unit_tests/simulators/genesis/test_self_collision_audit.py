# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""No-GPU unit tests for robot-agnostic PH-5 self-collision and contact-attribution audit."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jiuwensymbiosis.simulators.backends.genesis.self_collision_audit import (
    SelfCollisionPolicy,
    audit_genesis_self_collision_pairs,
    classify_genesis_contacts,
)


def _write_mini_urdf(path: Path) -> Path:
    path.write_text(
        """<robot name="mini_mobile">
  <link name="chassis"/>
  <link name="wheel_0"/>
  <link name="torso"/>
  <link name="arm_l"/>
  <link name="arm_r"/>
  <joint name="j_w0" type="continuous"><parent link="chassis"/><child link="wheel_0"/></joint>
  <joint name="j_t" type="revolute"><parent link="chassis"/><child link="torso"/></joint>
  <joint name="j_l" type="revolute"><parent link="torso"/><child link="arm_l"/></joint>
  <joint name="j_r" type="revolute"><parent link="torso"/><child link="arm_r"/></joint>
</robot>
""",
        encoding="utf-8",
    )
    return path


def _mini_policy() -> SelfCollisionPolicy:
    return SelfCollisionPolicy.from_dict(
        {
            "schema_version": 1,
            "name": "mini_test_policy",
            "support_link_patterns": ["wheel_*"],
            "allowed_support_env_roles": ["floor"],
            "required_active_pairs": [
                ["arm_l", "arm_r"],
                ["arm_l", "chassis"],
                ["arm_r", "chassis"],
            ],
            "required_active_pairs_genesis_only": [["torso", "wheel_0"]],
            "documented_exclusions": [
                {
                    "category": "wheel_arm_ignored_demo",
                    "applies_to": ["genesis", "curobo"],
                    "rationale": "Test exclusion for wheel vs arms",
                    "pairs": [["wheel_0", "arm_l"], ["wheel_0", "arm_r"]],
                },
                {
                    "category": "curobo_only_torso_wheel",
                    "applies_to": ["curobo"],
                    "rationale": "Active in Genesis, ignored in cuRobo spheres only",
                    "pairs": [["torso", "wheel_0"]],
                },
            ],
        }
    )


def _fake_robot(valid_pairs: list[list[int]], *, self_collision: object = True, contacts: dict | None = None):
    links = [
        SimpleNamespace(name="chassis", geoms=[SimpleNamespace(idx=1)]),
        SimpleNamespace(name="wheel_0", geoms=[SimpleNamespace(idx=2)]),
        SimpleNamespace(name="torso", geoms=[SimpleNamespace(idx=3)]),
        SimpleNamespace(name="arm_l", geoms=[SimpleNamespace(idx=4)]),
        SimpleNamespace(name="arm_r", geoms=[SimpleNamespace(idx=5)]),
    ]
    solver = SimpleNamespace(
        _enable_collision=True,
        _enable_self_collision=self_collision,
        _enable_adjacent_collision=False,
        _enable_neutral_collision=False,
        collider=SimpleNamespace(_valid_collision_pairs=np.asarray(valid_pairs, dtype=int)),
    )
    default_contacts = {
        "geom_a": np.zeros(0, dtype=int),
        "geom_b": np.zeros(0, dtype=int),
        "valid_mask": np.zeros(0, dtype=bool),
        "penetration": np.zeros(0, dtype=float),
        "force_a": np.zeros((0, 3), dtype=float),
    }
    return SimpleNamespace(links=links, solver=solver, get_contacts=lambda: contacts or default_contacts)


def test_genesis_audit_passes_valid_pairs_and_fails_closed_on_tampering_or_disabled(tmp_path: Path):
    urdf = _write_mini_urdf(tmp_path / "mini.urdf")
    policy = _mini_policy()
    # Active: (1,4) chassis-arm_l, (1,5) chassis-arm_r, (4,5) arm_l-arm_r, (2,3) wheel_0-torso
    # Plus wheel_0 (2) vs floor (100) and wall (101)
    valid_pairs = [[1, 4], [1, 5], [4, 5], [2, 3], [2, 100], [2, 101]]
    env_roles = {100: ("floor_0", "floor"), 101: ("wall_0", "wall")}

    ok_report = audit_genesis_self_collision_pairs(_fake_robot(valid_pairs), urdf, policy, env_geom_roles=env_roles)
    assert ok_report["ok"] is True
    assert ok_report["missing_required_active_pairs"] == []
    assert ok_report["undocumented_excluded_pairs"] == []
    assert ok_report["missing_support_env_pairs"] == []

    # Tampered fixture 1: disable self_collision flag -> fails closed.
    disabled = audit_genesis_self_collision_pairs(
        _fake_robot(valid_pairs, self_collision=False), urdf, policy, env_geom_roles=env_roles
    )
    assert disabled["ok"] is False and "solver_self_collision_disabled" in disabled["failures"]

    # Tampered fixture 2: remove required active pair (arm_l, arm_r) -> fails closed!
    tampered_pairs = [p for p in valid_pairs if p != [4, 5]]
    tampered = audit_genesis_self_collision_pairs(_fake_robot(tampered_pairs), urdf, policy, env_geom_roles=env_roles)
    assert tampered["ok"] is False
    assert ["arm_l", "arm_r"] in tampered["missing_required_active_pairs"]

    # Tampered fixture 3: remove wheel_0 vs wall pair -> fails closed!
    no_wall_pair = [p for p in valid_pairs if p != [2, 101]]
    tampered_wall = audit_genesis_self_collision_pairs(
        _fake_robot(no_wall_pair), urdf, policy, env_geom_roles=env_roles
    )
    assert tampered_wall["ok"] is False
    assert any(m["env_id"] == "wall_0" for m in tampered_wall["missing_support_env_pairs"])


def test_collision_readback_rejects_invalid_sdk_data(tmp_path: Path):
    urdf = _write_mini_urdf(tmp_path / "mini.urdf")
    policy = _mini_policy()
    with pytest.raises(TypeError, match="self_collision"):
        audit_genesis_self_collision_pairs(_fake_robot([], self_collision="off"), urdf, policy)
    with pytest.raises(ValueError, match="shape"):
        audit_genesis_self_collision_pairs(_fake_robot([[1, 2, 3]]), urdf, policy)
    with pytest.raises(ValueError, match="geom_a"):
        classify_genesis_contacts(_fake_robot([], contacts={"geom_b": np.array([1])}), policy, env_geom_roles={})

    with pytest.raises(ValueError, match="geom_a"):
        classify_genesis_contacts(
            _fake_robot([], contacts={"valid_mask": np.array([[True]])}), policy, env_geom_roles={}
        )


def test_contact_classification_separates_legal_wheel_floor_from_wheel_wall_and_self():
    policy = _mini_policy()
    env_roles = {100: ("floor_0", "floor"), 101: ("wall_0", "wall")}

    # 1) Clean support: wheel_0 (2) touching floor (100) only.
    clean_contacts = {
        "geom_a": np.array([2]),
        "geom_b": np.array([100]),
        "valid_mask": np.array([True]),
        "penetration": np.array([0.0008]),
        "force_a": np.array([[0.0, 0.0, 250.0]]),
    }
    res_clean = classify_genesis_contacts(_fake_robot([], contacts=clean_contacts), policy, env_geom_roles=env_roles)
    assert res_clean["clean"] is True
    assert len(res_clean["legal_support_contacts"]) == 1

    assert "position_m" not in res_clean["legal_support_contacts"][0]
    for position in (None, np.array([[1.0, 2.0]]), np.array([[1.0, 2.0, 0.0]])):
        sample = {**clean_contacts, "position": position}
        classified = classify_genesis_contacts(_fake_robot([], contacts=sample), policy, env_geom_roles=env_roles)
        point = classified["legal_support_contacts"][0].get("position_m")
        assert point == ([1.0, 2.0, 0.0] if np.shape(position) == (1, 3) else None)

    # 2) Wheel touching wall (101) + self-contact (4 vs 5) + unattributed geom (999) -> ALL caught!
    bad_contacts = {
        "geom_a": np.array([2, 2, 4, 3]),
        "geom_b": np.array([100, 101, 5, 999]),
        "valid_mask": np.array([True, True, True, True]),
        "penetration": np.array([0.0008, 0.002, 0.005, 0.001]),
        "force_a": np.array([[0, 0, 250], [100, 0, 0], [50, 0, 0], [10, 0, 0]], dtype=float),
    }
    res_bad = classify_genesis_contacts(_fake_robot([], contacts=bad_contacts), policy, env_geom_roles=env_roles)
    assert res_bad["clean"] is False
    assert len(res_bad["legal_support_contacts"]) == 1
    assert len(res_bad["illegal_env_contacts"]) == 1 and res_bad["illegal_env_contacts"][0]["env_role"] == "wall"
    assert len(res_bad["self_contacts"]) == 1 and res_bad["self_contacts"][0]["link_a"] == "arm_l"
    assert len(res_bad["unattributed_contacts"]) == 1 and res_bad["unattributed_contacts"][0]["env_geom"] == 999


def test_empty_role_allowlist_and_exclusion_backends_do_not_expand_to_defaults():
    policy = {"schema_version": 1, "name": "example", "allowed_support_env_roles": []}
    assert SelfCollisionPolicy.from_dict(policy).allowed_support_env_roles == ()
    rule = {"category": "internal", "rationale": "example", "pairs": [["a", "b"]], "applies_to": []}
    with pytest.raises(ValueError, match="applies_to"):
        SelfCollisionPolicy.from_dict({**policy, "documented_exclusions": [rule]})


@pytest.mark.parametrize("field", ["allowed_support_env_roles", "applies_to"])
def test_null_policy_lists_name_the_invalid_field(field):
    data = {"schema_version": 1, "name": "sample"}
    if field == "applies_to":
        data["documented_exclusions"] = [{"applies_to": None}]
    else:
        data[field] = None
    with pytest.raises(ValueError, match=field):
        SelfCollisionPolicy.from_dict(data)
