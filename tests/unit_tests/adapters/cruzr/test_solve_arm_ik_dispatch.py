# coding: utf-8
"""solve_arm_ik dispatches to pinocchio when available, else the legacy DLS."""

import pytest

from jiuwensymbiosis.adapters.cruzr.geometry import ARM_JOINTS, ArmTarget, solve_arm_ik
from jiuwensymbiosis.kinematics.ik import IKResult
from jiuwensymbiosis.kinematics.urdf_chain import Chain, Joint
from jiuwensymbiosis.motion import dual_arm as _da


def _tgt():
    return ArmTarget("left", (0.40, 0.20, 0.65), (1, 0, 0), (0, 1, 0), (-0.09, 0.0, 0.0))


def _fixed():
    return {
        "lifter_pitch_1_joint": 0.0,
        "lifter_pitch_2_joint": 0.0,
        "lifter_pitch_3_joint": 0.0,
        "waist_yaw_joint": 0.0,
    }


def test_dispatch_uses_pinocchio_when_available(monkeypatch):
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    called = {}

    def _fake_pin(urdf_path, arm_joints, leaf_link, limits, *a, **k):
        called["urdf"] = urdf_path
        called["leaf"] = leaf_link
        return IKResult(q=dict.fromkeys(arm_joints, 0.1), converged=True, pos_err_m=0.001, normal_err=0.001, iters=3)

    monkeypatch.setattr(pik, "pin_available", lambda: True)
    monkeypatch.setattr(pik, "solve_pose_ik_pin", _fake_pin)
    chain = Chain(joints=[], urdf_path="/some.urdf", leaf_link="L_sixforce_link")
    res = solve_arm_ik(chain, _fixed(), "left", _tgt())
    assert called["urdf"] == "/some.urdf" and called["leaf"] == "L_sixforce_link"
    assert res.converged and set(res.q) == set(ARM_JOINTS["left"])


def test_dispatch_falls_back_to_dls_when_pin_unavailable(monkeypatch):
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    legacy = {}

    def _fake_dls(chain, q_fixed, arm_joints, *a, **k):
        legacy["hit"] = True
        return IKResult(q=dict.fromkeys(arm_joints, 0.0), converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    monkeypatch.setattr(pik, "pin_available", lambda: False)
    # The DLS fallback now lives with the shared two-arm IK, not in the body's geometry.
    monkeypatch.setattr(_da, "ik_solve_pose", _fake_dls)
    chain = Chain(joints=[], urdf_path="/some.urdf", leaf_link="L_sixforce_link")
    res = solve_arm_ik(chain, _fixed(), "left", _tgt())
    assert legacy.get("hit") is True and res.converged


def test_dispatch_forwards_check_collision_and_package_dir(monkeypatch):
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    seen = {}

    def _fake_pin(urdf_path, arm_joints, leaf_link, limits, *a, **k):
        seen["check_collision"] = k.get("check_collision")
        seen["package_dir"] = k.get("package_dir")
        return IKResult(q=dict.fromkeys(arm_joints, 0.0), converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    monkeypatch.setattr(pik, "pin_available", lambda: True)
    monkeypatch.setattr(pik, "solve_pose_ik_pin", _fake_pin)
    chain = Chain(joints=[], urdf_path="/some.urdf", leaf_link="L_sixforce_link")
    solve_arm_ik(chain, _fixed(), "left", _tgt(), check_collision=True, package_dir="/pkg")
    assert seen["check_collision"] is True and seen["package_dir"] == "/pkg"


def _window_chain() -> Chain:
    """Declared revolute plus a limitless continuous joint, so the two windows differ."""
    return Chain(
        joints=[
            Joint("spin", "continuous", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), None, None),
            Joint("shoulder", "revolute", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -1.0, 1.0),
        ],
        urdf_path="/some.urdf",
        leaf_link="L_sixforce_link",
    )


class _NQJoint:
    def __init__(self, nq: int) -> None:
        self.nq = nq


class _NQModel:
    def __init__(self, nq_by_name: dict[str, int]) -> None:
        self._ids = {name: index + 1 for index, name in enumerate(nq_by_name)}
        self.joints = {index: _NQJoint(nq_by_name[name]) for name, index in self._ids.items()}

    def existJointName(self, name: str) -> bool:
        return name in self._ids

    def getJointId(self, name: str) -> int:
        return self._ids[name]


def _commanded_names() -> list[str]:
    return [*ARM_JOINTS["left"], *_fixed()]


def _install_model(monkeypatch, nq_by_name: dict[str, int]) -> dict:
    """Run the real nq probe against a fake model. Returns the capability it reported."""
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    model = _NQModel(nq_by_name)
    monkeypatch.setattr(pik, "_model", lambda _path: (model, None))
    seen: dict = {}
    real = pik.scalar_angle_capability

    def _spy(urdf_path, arm_joints, q_fixed=None):
        seen["capability"] = real(urdf_path, arm_joints, q_fixed)
        return seen["capability"]

    monkeypatch.setattr(pik, "scalar_angle_capability", _spy)
    return seen


def _scalar_names(nq: int) -> dict[str, int]:
    return dict.fromkeys(_commanded_names(), nq)


def test_dispatch_passes_ik_search_bounds_when_nq_is_one(monkeypatch):
    """Production mapping under the nq==1 probe. ``chain.limits()`` omits ``spin``."""
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    chain = _window_chain()
    seen = _install_model(monkeypatch, _scalar_names(1))
    recorded: dict = {}

    def _fake_pin(_urdf, _arm_joints, _leaf, limits, *_a, **_k):
        recorded["limits"] = limits
        return IKResult(q=dict.fromkeys(_arm_joints, 0.1), converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    monkeypatch.setattr(pik, "pin_available", lambda: True)
    monkeypatch.setattr(pik, "solve_pose_ik_pin", _fake_pin)
    solve_arm_ik(chain, _fixed(), "left", _tgt())
    assert seen["capability"] == "ok"
    assert recorded["limits"] == chain.ik_search_bounds()
    assert recorded["limits"] != chain.limits()
    assert "spin" in recorded["limits"]
    assert "spin" not in chain.limits()


def test_dispatch_skips_pinocchio_when_nq_is_not_one(monkeypatch):
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    chain = _window_chain()
    seen = _install_model(monkeypatch, _scalar_names(2))
    recorded = {"pin": False, "calls": 0}

    def _fake_pin(*_a, **_k):
        recorded["pin"] = True
        return IKResult(q={}, converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    def _fake_dls(_chain, _q_fixed, arm_joints, *_a, **k):
        recorded["calls"] += 1
        recorded["limits"] = k.get("limits")
        recorded["check_collision"] = k.get("check_collision")
        return IKResult(q=dict.fromkeys(arm_joints, 0.0), converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    monkeypatch.setattr(pik, "pin_available", lambda: True)
    monkeypatch.setattr(pik, "solve_pose_ik_pin", _fake_pin)
    monkeypatch.setattr(_da, "ik_solve_pose", _fake_dls)
    solve_arm_ik(chain, _fixed(), "left", _tgt(), check_collision=True, package_dir="/pkg")
    assert seen["capability"] == "non_scalar"
    assert recorded["pin"] is False
    assert recorded["calls"] == 1
    assert recorded["check_collision"] is False
    assert recorded["limits"] == chain.ik_search_bounds()


def test_q_fixed_non_scalar_joint_skips_pinocchio(monkeypatch):
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    nq = _scalar_names(1)
    nq["waist_yaw_joint"] = 2
    seen = _install_model(monkeypatch, nq)
    recorded = {"pin": False}

    def _fake_pin(*_a, **_k):
        recorded["pin"] = True
        return IKResult(q={}, converged=False, pos_err_m=1.0, normal_err=1.0, iters=1)

    def _fake_dls(_chain, _q_fixed, arm_joints, *_a, **_k):
        recorded["dls"] = True
        return IKResult(q=dict.fromkeys(arm_joints, 0.0), converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    monkeypatch.setattr(pik, "pin_available", lambda: True)
    monkeypatch.setattr(pik, "solve_pose_ik_pin", _fake_pin)
    monkeypatch.setattr(_da, "ik_solve_pose", _fake_dls)
    solve_arm_ik(_window_chain(), _fixed(), "left", _tgt())
    assert seen["capability"] == "non_scalar"
    assert recorded["pin"] is False
    assert recorded.get("dls") is True


def test_fallback_reuses_one_search_window_and_keeps_the_collision_gate(monkeypatch):
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    parses = {"n": 0}

    class _CountingChain(Chain):
        def ik_search_bounds(self):
            parses["n"] += 1
            return super().ik_search_bounds()

    base = _window_chain()
    chain = _CountingChain(joints=base.joints, urdf_path=base.urdf_path, leaf_link=base.leaf_link)
    seen = _install_model(monkeypatch, _scalar_names(1))
    recorded: dict = {}

    def _boom(*_a, **_k):
        raise RuntimeError("pin boom")

    def _fake_dls(_chain, _q_fixed, arm_joints, *_a, **k):
        recorded["limits"] = k.get("limits")
        recorded["check_collision"] = k.get("check_collision")
        recorded["package_dir"] = k.get("package_dir")
        return IKResult(q=dict.fromkeys(arm_joints, 0.0), converged=True, pos_err_m=0.0, normal_err=0.0, iters=1)

    monkeypatch.setattr(pik, "pin_available", lambda: True)
    monkeypatch.setattr(pik, "solve_pose_ik_pin", _boom)
    monkeypatch.setattr(_da, "ik_solve_pose", _fake_dls)
    solve_arm_ik(chain, _fixed(), "left", _tgt(), check_collision=True, package_dir="/pkg")
    assert seen["capability"] == "ok"
    assert parses["n"] == 1
    assert recorded["limits"] == chain.ik_search_bounds()
    assert recorded["check_collision"] is True
    assert recorded["package_dir"] == "/pkg"
    assert parses["n"] == 2  # the assertion above is the second parse; the solve parsed once


def test_solve_pose_ik_pin_rejects_nq_other_than_one():
    """Entry assert fires before any scalar write, including a non-scalar q_fixed joint."""
    import jiuwensymbiosis.kinematics.ik_pinocchio as pik

    def _call(model: _NQModel, arm: list[str], q_fixed: dict) -> None:
        path = "/tmp/jiuwen-scalar-q-not-a-urdf"
        previous = pik._MODELS.get(path)
        pik._MODELS[path] = (model, None)
        try:
            pik.solve_pose_ik_pin(
                path,
                arm,
                "leaf",
                dict.fromkeys(arm, (-1.0, 1.0)),
                (0.0, 0.0, 0.0),
                approach_target=(0.0, 0.0, 1.0),
                paddle_target=(1.0, 0.0, 0.0),
                tool_approach_local=(0.0, 0.0, 1.0),
                tool_paddle_local=(1.0, 0.0, 0.0),
                tcp_offset_local=(0.0, 0.0, 0.0),
                q_fixed=q_fixed,
            )
        finally:
            if previous is None:
                pik._MODELS.pop(path, None)
            else:
                pik._MODELS[path] = previous

    with pytest.raises(pik.PinocchioScalarQUnsupported, match="spin"):
        _call(_NQModel({"spin": 2}), ["spin"], {})
    with pytest.raises(pik.PinocchioScalarQUnsupported, match="waist"):
        _call(_NQModel({"arm": 1, "waist": 2}), ["arm"], {"waist": 0.2})
