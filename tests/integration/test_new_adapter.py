# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Tests for the ``scripts/new_adapter`` generator.

Each preset is generated into the real ``jiuwensymbiosis/adapters/`` tree (the
import path is hard-coded there), checked, then removed. Generation, validate and
smoke all run as subprocesses with ``PYTHONPATH``/cwd pinned to this repo, so the
test never imports the generated module in-process and cleanup is a plain delete.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jiuwensymbiosis.env.protocol import MotionSample
from scripts.new_adapter import checks
from scripts.new_adapter.spec import Spec

# Heavyweight: each case generates a real adapter into the repo tree, validates
# and smoke-tests it as a subprocess (4-15s each, ~100s total). Marked as
# integration so the fast unit suite can select it out with -m "not integration".
pytestmark = pytest.mark.integration

# tests/integration/ is two levels below the repo root (``tests`` + this file's
# parent), so parents[2] reaches the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]

PRESETS = [
    Spec(name="gentest_scara", dof=4, end_effector="suction").normalized(),
    Spec(name="gentest_arm", dof=6, joint=True, end_effector="parallel").normalized(),
    Spec(name="gentest_vis", dof=6, end_effector="parallel", detection=True).normalized(),
]


def _flags(spec: Spec) -> list[str]:
    if spec.is_joint_ik:
        flags = [
            "--name",
            spec.name,
            "--motion-backend",
            "joint_ik",
            "--joint-count",
            str(spec.joint_count),
            "--end-effector",
            spec.end_effector,
            "--connection",
            spec.connection,
        ]
        if spec.detection:
            flags.append("--detection")
        elif spec.camera:
            flags.append("--camera")
        if spec.servo:
            flags.append("--servo")
        return flags
    flags = [
        "--name",
        spec.name,
        "--dof",
        str(spec.dof),
        "--end-effector",
        spec.end_effector,
        "--tool",
        spec.tool_geometry,
        "--connection",
        spec.connection,
    ]
    if spec.joint:
        flags.append("--joint")
    if spec.detection:
        flags.append("--detection")
    elif spec.camera:
        flags.append("--camera")
    return flags


def _run_generator(spec: Spec) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.new_adapter.main",
            *_flags(spec),
            "--non-interactive",
            "--force",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def cleanup():
    """Remove any adapter/config dirs the test created, even on failure."""
    names: list[str] = []
    yield names
    for name in names:
        shutil.rmtree(REPO_ROOT / "jiuwensymbiosis" / "adapters" / name, ignore_errors=True)
        shutil.rmtree(REPO_ROOT / "configs" / name, ignore_errors=True)


@pytest.fixture(scope="module")
def generated_presets():
    """Generate shared presets once for all read-only structural checks."""
    generated: dict[str, subprocess.CompletedProcess] = {}
    try:
        for spec in PRESETS:
            proc = _run_generator(spec)
            generated[spec.name] = proc
            if proc.returncode != 0:
                pytest.fail(f"generator failed for {spec.name}:\n{proc.stdout}\n{proc.stderr}")
        yield generated
    finally:
        for spec in PRESETS:
            shutil.rmtree(REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name, ignore_errors=True)
            shutil.rmtree(REPO_ROOT / "configs" / spec.name, ignore_errors=True)


@pytest.mark.parametrize("spec", PRESETS, ids=lambda s: s.name)
def test_generated_adapter_passes_checks(spec, generated_presets):
    proc = generated_presets[spec.name]
    assert proc.returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    for fname in ("__init__.py", "config.py", "lowlevel.py", "env.py", "api.py", "session.py"):
        assert (adapter_dir / fname).is_file(), f"missing {fname}"
    assert (REPO_ROOT / "configs" / spec.name / "default.yaml").is_file()

    module = f"jiuwensymbiosis.adapters.{spec.name}"

    # Static structural validation: zero ERROR.
    v = checks.run_validate(module)
    assert v.ok, f"validate failed:\n{v.detail}"

    # Runtime smoke (mock env connected): zero FAIL.
    s = checks.run_smoke(module)
    assert s.ok, f"smoke failed:\n{s.detail}"

    # The generated adapter must work through the same admission preparation
    # as installed GUIs/official CLI, without connecting the mock or hardware.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from jiuwensymbiosis.runtime import prepare_binding; "
            "import sys; b = prepare_binding(sys.argv[1]); assert 'can:can0' in b.resources",
            str(REPO_ROOT / "configs" / spec.name / "default.yaml"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("spec", PRESETS, ids=lambda s: s.name)
def test_capabilities_aligned_in_env(spec, generated_presets):
    assert generated_presets[spec.name].returncode == 0
    env_text = (REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name / "env.py").read_text(encoding="utf-8")
    for cap in spec.capabilities:
        assert f'"{cap}"' in env_text, f"capability {cap} missing from env.py"


@pytest.mark.parametrize("spec", PRESETS, ids=lambda s: s.name)
def test_driver_methods_marked_pending(spec, generated_presets):
    assert generated_presets[spec.name].returncode == 0
    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    pending = checks.scan_pending(adapter_dir)
    # The driver's lifecycle + motion methods are always generated as mocks.
    assert "lowlevel.py" in pending
    for method in ("connect", "disconnect", "get_pose", "home", "move_to_pose_blocking"):
        assert method in pending["lowlevel.py"], f"{method} not flagged pending"
    if spec.joint:
        assert {"get_angles", "move_joint_blocking"} <= set(pending["lowlevel.py"])


def test_generated_adapter_is_black_clean(generated_presets):
    """The generator auto-formats its output, so black --check is a no-op.

    black is optional / best-effort (see ``checks.format_with_black``): skip
    cleanly when it is not installed instead of failing. ``python -m black``
    exits non-zero (not FileNotFoundError) when the module is absent, so detect
    it up front via ``importlib`` rather than trying to catch the subprocess.
    """
    if importlib.util.find_spec("black") is None:
        pytest.skip("black not installed")

    spec = PRESETS[1]
    assert generated_presets[spec.name].returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "black",
            "--line-length",
            "100",
            "--check",
            "--fast",
            str(adapter_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"generated code not black-clean:\n{proc.stderr}"


def test_can_connection_config_flows_to_driver(cleanup):
    spec = Spec(name="gentest_can", dof=6, joint=True, end_effector="parallel").normalized()
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    config_text = (adapter_dir / "config.py").read_text(encoding="utf-8")
    env_text = (adapter_dir / "env.py").read_text(encoding="utf-8")
    lowlevel_text = (adapter_dir / "lowlevel.py").read_text(encoding="utf-8")
    yaml_text = (REPO_ROOT / "configs" / spec.name / "default.yaml").read_text(encoding="utf-8")

    assert 'connection: str = "can"' in config_text
    assert "can_port" in config_text
    assert "can_bitrate" in config_text
    assert "can_port=cfg.can_port" in env_text
    assert "can_bitrate=cfg.can_bitrate" in env_text
    assert "tool_offset_mm=cfg.tool_offset_mm" in env_text
    assert "home_pose_xyzrxryrz_mm_deg=cfg.home_pose_xyzrxryrz_mm_deg" in env_text
    assert "offline/mock fallbacks only" in lowlevel_text
    assert "CAN reference shape" in lowlevel_text
    assert "from robot_sdk import RobotClient" in lowlevel_text
    assert "self._client = RobotClient" in lowlevel_text
    assert "def _open_can_client" not in lowlevel_text
    assert "from your_robot_sdk" not in lowlevel_text
    assert "CanRobotClient" not in lowlevel_text
    assert 'connection: "can"' in yaml_text


def test_joint_limits_emitted_when_joint_enabled(cleanup):
    spec = Spec(name="gentest_jlim", dof=6, joint=True, end_effector="parallel").normalized()
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    config_text = (adapter_dir / "config.py").read_text(encoding="utf-8")
    env_text = (adapter_dir / "env.py").read_text(encoding="utf-8")

    assert "joint_limits:" in config_text
    assert "def joint_limits(self)" in env_text
    assert 'getattr(self._cfg, "joint_limits", None)' in env_text
    assert "raise AttributeError" in env_text
    yaml_text = (REPO_ROOT / "configs" / spec.name / "default.yaml").read_text(encoding="utf-8")
    assert "# joint_limits:" in yaml_text
    assert "#   J1: [-360.0, 360.0]" in yaml_text

    module = f"jiuwensymbiosis.adapters.{spec.name}"
    assert checks.run_validate(module).ok, "validate failed"
    assert checks.run_smoke(module).ok, "smoke failed"


def test_no_joint_limits_when_joint_disabled(cleanup):
    """A non-joint adapter must NOT emit joint_limits (no move_joint tool)."""
    spec = Spec(name="gentest_nojlim", dof=4, end_effector="suction").normalized()
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    config_text = (adapter_dir / "config.py").read_text(encoding="utf-8")
    env_text = (adapter_dir / "env.py").read_text(encoding="utf-8")
    yaml_text = (REPO_ROOT / "configs" / spec.name / "default.yaml").read_text(encoding="utf-8")
    assert "joint_limits" not in config_text
    assert "joint_limits" not in env_text
    assert "joint_limits" not in yaml_text


@pytest.mark.parametrize(
    "spec",
    [
        Spec(name="gentest_malformed", dof=6, joint=True, end_effector="parallel").normalized(),
        Spec(name="gentest_ik_limits", motion_backend="joint_ik", joint_count=5, end_effector="parallel").normalized(),
    ],
    ids=lambda spec: spec.name,
)
def test_generated_from_dict_handles_malformed_joint_limits(spec, cleanup):
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0

    import importlib

    mod = importlib.import_module(f"jiuwensymbiosis.adapters.{spec.name}.config")
    cfg_cls = getattr(mod, f"{spec.prefix}Config")
    names = spec.arm_joint_names if spec.is_joint_ik else cfg_cls.joint_names
    good = {names[0]: [-180.0, 180.0]}
    assert cfg_cls.from_dict({"joint_limits": good}).joint_limits == {names[0]: (-180.0, 180.0)}
    for bad in ([], {names[0]: [1, 2, 3]}, {names[0]: ["a", "b"]}, {**good, names[1]: "bad"}):
        with pytest.raises(ValueError, match="joint_limits"):
            cfg_cls.from_dict({"joint_limits": bad})
    if not spec.is_joint_ik:
        ll = importlib.import_module(f"jiuwensymbiosis.adapters.{spec.name}.lowlevel")
        env = importlib.import_module(f"jiuwensymbiosis.adapters.{spec.name}.env")
        body = getattr(env, spec.env_cls)(cfg_cls())
        driver = body.low_level = getattr(ll, spec.driver_cls)()
        driver.move_joint_blocking([1, 2, 3, 4, 5, 6])
        body.move_joint({"J2": 20.0})
        assert driver.get_angles() == [1, 20, 3, 4, 5, 6]


JOINT_IK_PRESETS = [
    Spec(name="gjik_par", motion_backend="joint_ik", joint_count=5, end_effector="parallel").normalized(),
    Spec(name="gjik_suc", motion_backend="joint_ik", joint_count=6, end_effector="suction").normalized(),
    Spec(
        name="gjik_vis",
        motion_backend="joint_ik",
        joint_count=6,
        end_effector="parallel",
        detection=True,
        servo=True,
    ).normalized(),
]


@pytest.mark.parametrize("spec", JOINT_IK_PRESETS, ids=lambda s: s.name)
def test_joint_ik_adapter_passes_checks(spec, cleanup):
    """Every joint_ik combo (gripper / suction / vision+servo) validates and smokes."""
    cleanup.append(spec.name)

    proc = _run_generator(spec)
    assert proc.returncode == 0, f"generator failed:\n{proc.stdout}\n{proc.stderr}"

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    for fname in ("__init__.py", "config.py", "lowlevel.py", "env.py", "api.py", "session.py"):
        assert (adapter_dir / fname).is_file(), f"missing {fname}"

    module = f"jiuwensymbiosis.adapters.{spec.name}"
    assert checks.run_validate(module).ok, "validate failed"
    assert checks.run_smoke(module).ok, "smoke failed"


@pytest.mark.parametrize("backend", ["sdk_cartesian", "joint_ik"])
def test_generated_motion_receipts_use_driver_feedback(backend, cleanup, monkeypatch):
    spec = Spec(name=f"gfeedback_{backend}", motion_backend=backend).normalized()
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0
    package = f"jiuwensymbiosis.adapters.{spec.name}"
    cfg = getattr(importlib.import_module(f"{package}.config"), spec.config_cls)()
    env = getattr(importlib.import_module(f"{package}.env"), spec.env_cls)(cfg)
    api = getattr(importlib.import_module(f"{package}.api"), spec.api_cls)(env)
    driver = SimpleNamespace(
        get_pose=lambda: SimpleNamespace(x=100, y=0, z=190, rx=180, ry=0, rz=0),
        home=lambda: None,
        move_to_pose_blocking=lambda pose: None,
    )
    monkeypatch.setattr(env, "_require_cartesian", lambda: driver)
    assert api.home() is None
    assert api.goto_xyzr(100, 0, 200, r=0) is None

    sample = MotionSample(flange=SimpleNamespace(x=95, y=0, z=199), goal_reached=False, dispatched=True)
    driver.home = lambda: sample
    driver.move_to_pose_blocking = lambda pose: sample
    relative = api.move_direction("up", 10)
    assert relative["direction"] == "up"
    assert relative["distance_mm"] == 10
    assert relative["pose"] == {"x": 100, "y": 0, "z": 200}
    for receipt in (api.home(), api.goto_xyzr(100, 0, 200, r=0), relative):
        assert receipt["evidence"] == "measured" and receipt["ok"] is False
        assert receipt["goal_reached"] is False
        assert receipt["actual_pose"] == {"x": 95, "y": 0, "z": 199}


def test_joint_ik_seams_are_the_only_pending(cleanup):
    """The joint_ik skeleton flags exactly the transport + FK/IK seams as mocks."""
    spec = JOINT_IK_PRESETS[0]
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    pending = checks.scan_pending(adapter_dir)
    assert set(pending) == {"lowlevel.py"}, f"only lowlevel seams should be pending, got {sorted(pending)}"
    for method in (
        "open",
        "close",
        "precheck",
        "read_arm_joints",
        "send_arm_joints",
        "read_effector",
        "send_effector",
        "forward_kinematics",
        "inverse_kinematics",
    ):
        assert method in pending["lowlevel.py"], f"{method} not flagged pending"


def test_joint_ik_output_is_generic(cleanup):
    """Generated joint_ik code must name no concrete SDK/body and reuse the core."""
    spec = JOINT_IK_PRESETS[2]  # the richest combo (vision + servo + gripper)
    cleanup.append(spec.name)
    assert _run_generator(spec).returncode == 0

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    blob = "\n".join(
        (adapter_dir / f).read_text(encoding="utf-8")
        for f in ("config.py", "lowlevel.py", "env.py", "api.py", "session.py")
    ).lower()
    for trace in ("lerobot", "sofollower", "robotkinematics", "so101", "so-101"):
        assert trace not in blob, f"generated code leaks a concrete SDK/body name: {trace}"

    lowlevel = (adapter_dir / "lowlevel.py").read_text(encoding="utf-8")
    assert "from jiuwensymbiosis.adapters._common.kinematic_driver import" in lowlevel
    assert "KinematicArmDriver" in lowlevel  # reuses the shared motion core


def test_joint_ik_composes_orthogonal_capabilities(cleanup):
    """Suction / vision / servo compose by reusing the existing capability machinery."""
    suction = JOINT_IK_PRESETS[1]
    vision = JOINT_IK_PRESETS[2]
    cleanup.extend([suction.name, vision.name])
    assert _run_generator(suction).returncode == 0
    assert _run_generator(vision).returncode == 0

    suc_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / suction.name
    suc_api = (suc_dir / "api.py").read_text(encoding="utf-8")
    suc_env = (suc_dir / "env.py").read_text(encoding="utf-8")
    # Suction binds the two suction specs and forwards to the generic defaults (no
    # bespoke gripper override), plus the effector seam.
    assert "@implements(ACTIVATE_SUCTION)" in suc_api
    assert "defaults.deactivate_suction(self)" in suc_api
    assert "open_gripper" not in suc_api
    assert '"grasp.suction"' in suc_env
    assert "send_effector" in (suc_dir / "lowlevel.py").read_text(encoding="utf-8")

    vis_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / vision.name
    vis_api = (vis_dir / "api.py").read_text(encoding="utf-8")
    vis_env = (vis_dir / "env.py").read_text(encoding="utf-8")
    # Vision binds the detection specs as honest stubs — no default can guess a
    # body's calibration; servo just declares the capability.
    assert "@implements(GET_GRASP_INFO_SIMPLE)" in vis_api
    assert "not_implemented" in vis_api
    for cap in ('"vision.camera"', '"vision.detection"', '"motion.servo"'):
        assert cap in vis_env


def test_non_can_connection_is_placeholder_but_valid(cleanup):
    spec = Spec(name="gentest_tcp", dof=6, end_effector="none", connection="tcp").normalized()
    cleanup.append(spec.name)

    proc = _run_generator(spec)
    assert proc.returncode == 0, f"generator failed:\n{proc.stdout}\n{proc.stderr}"
    assert "tcp 当前先生成空连接模板，后续会实现更完整模板" in proc.stdout

    adapter_dir = REPO_ROOT / "jiuwensymbiosis" / "adapters" / spec.name
    config_text = (adapter_dir / "config.py").read_text(encoding="utf-8")
    env_text = (adapter_dir / "env.py").read_text(encoding="utf-8")
    lowlevel_text = (adapter_dir / "lowlevel.py").read_text(encoding="utf-8")

    assert 'connection: str = "tcp"' in config_text
    assert "host" in config_text
    assert "port" in config_text
    assert "connection_note" in config_text
    assert "host=cfg.host" in env_text
    assert "port=cfg.port" in env_text
    assert "tcp 模板当前是占位版本" in lowlevel_text

    module = f"jiuwensymbiosis.adapters.{spec.name}"
    assert checks.run_validate(module).ok
    assert checks.run_smoke(module).ok
