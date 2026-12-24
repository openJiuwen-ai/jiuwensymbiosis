# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""A passive Piper bus sample decodes to one arm's state, or says why it cannot."""

from __future__ import annotations

import dataclasses
import importlib.abc
import importlib.util
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import jiuwensymbiosis.adapters.piper as piper
from jiuwensymbiosis.adapters._common.socketcan import BusSample
from jiuwensymbiosis.adapters.piper import can_probe

from . import _piper_sdk_oracle as oracle

REPO_ROOT = Path(__file__).resolve().parents[4]

# Frames captured on the bench (2026-11-10): one arm enabled at its observation pose...
_OBSERVING = {
    0x2A1: "0100000000000000",
    0x2A5: "000000000000f8f9",
    0x2A6: "ffff02f400000000",
    0x2A7: "0001018900000000",
    **{0x261 + i: "00e600261f400000" for i in range(6)},
}
# ...and the other folded at rest with its motors off.
_RESTING = {
    0x2A1: "0000000000000000",
    0x2A5: "0000029dfffff8a0",
    0x2A6: "000007ba00000d6d",
    0x2A7: "00005ed0ffffebb4",
    **{0x261 + i: "00e600221c000000" for i in range(6)},
}
_OBSERVING_JOINTS = (0.0, 63.737, -64.78, 0.0, 65.929, 0.0)


def _frames(frames: dict[int, str], repeat: int = 60) -> list[tuple[int, bytes]]:
    """``repeat`` rounds of one frame per id: 60 rounds in 0.3 s is one arm's 200 Hz."""
    return [(can_id, bytes.fromhex(data)) for can_id, data in frames.items()] * repeat


def _sample(frames: dict[int, str], name: str = "can_left", *, repeat: int = 60, duration_s: float = 0.3):
    return BusSample.from_frames(name, duration_s, _frames(frames, repeat))


def test_enabled_arm_reports_mode_joints_and_voltage():
    arm = can_probe.report(_sample(_OBSERVING))

    assert arm.present and arm.more_than_one_sender is None
    assert (arm.feedback_offsets, arm.status_hz) == ((0x00,), pytest.approx(200.0))
    assert (arm.ctrl_mode, arm.arm_status) == ("CAN_CTRL", "NORMAL")
    assert arm.joints_deg == pytest.approx(_OBSERVING_JOINTS)
    assert arm.enabled is True and arm.voltage_v == pytest.approx(23.0)
    assert (arm.joints_comm_lost, arm.joints_at_limit, arm.driver_faults, arm.drivers_unheard) == ((), (), (), ())


def test_resting_arm_is_present_but_disabled():
    arm = can_probe.report(_sample(_RESTING, "can_right"))

    assert arm.present and arm.ctrl_mode == "STANDBY"
    assert arm.enabled is False and can_probe.describe(arm).startswith("Piper STANDBY/NORMAL, disabled,")
    assert arm.joints_deg == pytest.approx((0.669, -1.888, 1.978, 3.437, 24.272, -5.196))


def test_controller_and_driver_faults_are_named_per_joint():
    frames = dict(_OBSERVING)
    frames[0x2A1] = "0107000000000102"  # collision; err_code: J2 comm lost (bit 1), J1 at limit (bit 8)
    frames[0x263] = "00e6002623d00000"  # J3 driver: enabled + collision protection + stall
    arm = can_probe.report(_sample(frames))

    assert arm.arm_status == "COLLISION_OCCURRED"
    assert arm.joints_comm_lost == (2,) and arm.joints_at_limit == (1,)
    assert arm.driver_faults == ("J3 collision_protection", "J3 stall")


def test_a_fault_seen_once_during_the_listen_is_reported():
    faulty = dict(_OBSERVING)
    faulty[0x2A1] = "0100000000000020"  # J6 comm lost
    faulty[0x264] = "00e6002621410000"  # J4 driver: enabled + voltage too low, in one frame only
    arm = can_probe.report(BusSample.from_frames("can_left", 0.3, _frames(faulty, 1) + _frames(_OBSERVING, 59)))

    assert arm.joints_comm_lost == (6,) and arm.driver_faults == ("J4 voltage_too_low",)
    assert arm.ctrl_mode == "CAN_CTRL" and arm.enabled is True  # modes and enable are the latest values


def test_one_disabled_motor_makes_the_arm_disabled_and_is_named():
    frames = dict(_OBSERVING)
    frames[0x264] = "00e600261f000000"  # J4 driver without the enable bit
    arm = can_probe.report(_sample(frames))

    assert arm.motors_enabled == (True, True, True, False, True, True) and arm.enabled is False
    assert ", J4 disabled, " in can_probe.describe(arm)


def test_a_driver_heard_disabled_while_others_are_unheard_is_named_not_the_whole_arm():
    frames = {can_id: data for can_id, data in _OBSERVING.items() if not 0x262 <= can_id <= 0x266}
    frames[0x261] = "00e600261f000000"  # J1 driver without the enable bit; J2-J6 drivers not heard
    arm = can_probe.report(_sample(frames))

    assert arm.motors_enabled == (False, None, None, None, None, None) and arm.enabled is False
    text = can_probe.describe(arm)
    assert ", J1 disabled, " in text and ", disabled," not in text
    assert text.endswith(
        "; J2 driver not heard; J3 driver not heard; J4 driver not heard; J5 driver not heard; J6 driver not heard"
    )


def test_an_unheard_driver_leaves_its_joint_unknown_and_is_named():
    frames = {can_id: data for can_id, data in _OBSERVING.items() if can_id != 0x263}
    arm = can_probe.report(_sample(frames))

    assert arm.motors_enabled == (True, True, None, True, True, True) and arm.enabled is None
    assert arm.drivers_unheard == (3,)
    text = can_probe.describe(arm)
    assert ", enable unknown, " in text and text.endswith("; J3 driver not heard")
    # A driver heard disabled still makes the arm disabled, whatever the unheard one says.
    frames[0x264] = "00e600261f000000"
    assert can_probe.report(_sample(frames)).enabled is False


def test_voltage_is_the_lowest_driver_reading():
    frames = dict(_OBSERVING)
    frames[0x262] = "00d700261f400000"  # J2 driver at 21.5 V, the others at 23.0 V
    assert can_probe.report(_sample(frames)).voltage_v == pytest.approx(21.5)


def test_signature_frames_must_carry_eight_bytes():
    frames = dict(_OBSERVING)
    frames[0x2A1] = "0107"  # a 2-byte frame on the status id is not a Piper status
    arm = can_probe.report(_sample(frames))

    assert not arm.present and arm.joints_deg is None


@pytest.mark.parametrize("can_id", [0x2A5, 0x262])
def test_frames_of_another_length_on_piper_ids_mean_another_sender(can_id):
    sample = BusSample.from_frames("can_left", 0.3, _frames(_OBSERVING) + [(can_id, b"\x00\x01")])
    arm = can_probe.report(sample)

    assert arm.present and "another length" in (arm.more_than_one_sender or "")
    assert arm.joints_deg is None and arm.enabled is None and arm.drivers_unheard == ()


def test_a_driver_id_heard_only_with_another_length_is_another_sender_not_an_unheard_driver():
    frames = [*_frames({k: v for k, v in _OBSERVING.items() if k != 0x262}), *[(0x262, b"\x00\x01")] * 12]
    arm = can_probe.report(BusSample.from_frames("can_left", 0.3, frames))

    assert "another length" in (arm.more_than_one_sender or "") and "J2 driver not heard" not in can_probe.describe(arm)


def test_two_arms_on_the_default_ids_are_not_merged_into_one():
    sample = BusSample.from_frames("can_left", 0.3, _frames(_OBSERVING) + _frames(_RESTING))
    arm = can_probe.report(sample)

    assert arm.present and arm.status_hz == pytest.approx(400.0)
    assert arm.more_than_one_sender == "status frames at 400 Hz; one arm sends 200 Hz"
    assert (arm.ctrl_mode, arm.joints_deg, arm.motors_enabled, arm.enabled) == (None, None, None, None)
    assert can_probe.describe(arm) == (
        "more than one Piper sender (status frames at 400 Hz; one arm sends 200 Hz); state not decoded"
    )


def test_one_arm_at_the_shortest_listen_is_one_sender():
    """One frame more than 200 Hz predicts, in the shortest listen, still reads as one arm."""
    arm = can_probe.report(_sample(_OBSERVING, repeat=11, duration_s=can_probe.MIN_LISTEN_S))

    assert arm.status_hz == pytest.approx(220.0) and arm.more_than_one_sender is None and arm.enabled is True


def test_two_arms_that_lost_a_third_of_their_status_frames_are_still_two():
    """400 Hz less 30 % reads 280 Hz: above what one arm can reach, so not merged into one."""
    sample = BusSample.from_frames("can_left", 0.3, _frames(_OBSERVING, 42) + _frames(_RESTING, 42))
    arm = can_probe.report(sample)

    assert arm.status_hz == pytest.approx(280.0) and arm.more_than_one_sender is not None
    assert arm.joints_deg is None


def test_an_unavailable_drop_counter_is_reported_and_does_not_prevent_decoding():
    sample = dataclasses.replace(_sample(_OBSERVING), dropped=None)

    arm = can_probe.report(sample)

    assert arm.present and arm.joints_deg is not None
    assert arm.frames_dropped is None
    assert "receive-queue drop count unavailable" in can_probe.describe(arm)


def test_frames_dropped_by_the_host_leave_the_state_undecoded():
    """Lost frames hide whether one arm or two sent the rest, so nothing is decoded."""
    arm = can_probe.report(dataclasses.replace(_sample(_OBSERVING), dropped=7))

    assert arm.present and arm.frames_dropped == 7 and arm.more_than_one_sender is None
    assert (arm.ctrl_mode, arm.joints_deg, arm.motors_enabled, arm.enabled) == (None, None, None, None)
    assert can_probe.describe(arm) == (
        "Piper heard, but this host dropped 7 frames, so one sender cannot be told from two; "
        "state not decoded (listen again)"
    )
    quiet = can_probe.report(BusSample("can_left", 0.3, counts={0x123: 5}, dropped=2))
    assert can_probe.describe(quiet) == "no Piper heard in 0.30 s (5 frames, 2 dropped by this host)"


def _offset(frames: dict[int, str], offset: int) -> dict[int, str]:
    """The feedback group 0x2A1–0x2A8 moved by MasterSlaveConfig(feedback_offset); driver frames stay."""
    return {(can_id + offset if 0x2A1 <= can_id <= 0x2A8 else can_id): data for can_id, data in frames.items()}


@pytest.mark.parametrize("offset", [0x10, 0x20])
def test_an_offset_feedback_group_is_decoded_and_flagged(offset):
    arm = can_probe.report(_sample(_offset(_OBSERVING, offset)))

    assert arm.present and arm.feedback_offsets == (offset,) and arm.more_than_one_sender is None
    assert arm.joints_deg == pytest.approx(_OBSERVING_JOINTS) and arm.enabled is True
    assert can_probe.describe(arm).startswith(
        f"Piper with feedback ids offset by 0x{offset:02X} (0x{0x2A1 + offset:03X}..; "
        "piper_sdk's default parser does not read them) CAN_CTRL/NORMAL, enabled,"
    )


def test_two_feedback_groups_are_two_arms():
    sample = BusSample.from_frames("can_left", 0.3, _frames(_OBSERVING) + _frames(_offset(_RESTING, 0x20)))
    arm = can_probe.report(sample)

    assert arm.feedback_offsets == (0x00, 0x20) and arm.joints_deg is None
    assert arm.more_than_one_sender == "one arm per feedback group, groups at 0x2A1, 0x2C1"


def test_traffic_without_the_piper_signature_is_not_a_piper():
    arm = can_probe.report(_sample({0x123: "00", 0x2A1: "0000000000000000"}))

    assert not arm.present and arm.frames == 120
    assert arm.joints_deg is None and arm.enabled is None
    assert can_probe.describe(arm) == "no Piper heard in 0.30 s (120 frames)"


def test_describe_renders_every_decoded_field():
    arm = can_probe.PiperBusReport(
        interface="can_left",
        frames=600,
        listen_s=0.3,
        present=True,
        feedback_offsets=(0,),
        ctrl_mode="CAN_CTRL",
        arm_status="COLLISION_OCCURRED",
        joints_comm_lost=(2,),
        joints_at_limit=(1, 6),
        joints_deg=(0.0, 63.737, -64.78, 0.0, 65.929, -0.05),
        motors_enabled=(True, True, True, True, True, True),
        voltage_v=22.96,
        driver_faults=("J3 stall",),
        drivers_unheard=(5,),
    )

    assert can_probe.describe(arm) == (
        "Piper CAN_CTRL/COLLISION_OCCURRED, enabled, 23.0V, joints [0.0, 63.7, -64.8, 0.0, 65.9, -0.1]; "
        "J3 stall; J2 comm lost; J1 at limit; J6 at limit; J5 driver not heard"
    )
    no_drivers = dataclasses.replace(arm, motors_enabled=(None,) * 6, voltage_v=None, driver_faults=())
    assert ", enable unknown, ?V, " in can_probe.describe(no_drivers)


def test_derived_enable_state_is_in_the_json_record():
    record = dataclasses.asdict(can_probe.report(_sample(_RESTING)))

    assert record["enabled"] is False and record["feedback_offsets"] == (0,)


# Our fault name for each piper_sdk foc_status fault field.
_SDK_FAULT_NAMES = {
    "voltage_too_low": "voltage_too_low",
    "motor_overheating": "motor_overheating",
    "driver_overcurrent": "driver_overcurrent",
    "driver_overheating": "driver_overheating",
    "collision_status": "collision_protection",
    "driver_error_status": "driver_error",
    "stall_status": "stall",
}


def _assert_decoded_as_the_sdk(frames: dict[int, bytes], sdk: dict) -> None:
    arm = can_probe.report(BusSample.from_frames("can_x", 1.0, frames.items()))
    status = frames[0x2A1]
    pairs = ((arm.ctrl_mode, sdk["ctrl_mode"], status[0]), (arm.arm_status, sdk["arm_status"], status[1]))
    for ours, theirs, raw in pairs:
        assert ours == (theirs if theirs != "UNKNOWN" else f"UNKNOWN_0x{raw:02X}")
    assert arm.joints_comm_lost == tuple(sdk["comm_lost"]) and arm.joints_at_limit == tuple(sdk["at_limit"])
    assert arm.joints_deg == tuple(value / 1000.0 for value in sdk["joints_mdeg"])
    assert arm.motors_enabled == tuple(sdk["enabled"])
    assert arm.voltage_v == min(sdk["voltage_dv"]) / 10.0
    assert set(arm.driver_faults) == {
        f"J{joint} {_SDK_FAULT_NAMES[name]}" for joint, names in enumerate(sdk["faults"], 1) for name in names
    }


def test_decoding_agrees_with_the_recorded_piper_sdk_parser():
    """piper_sdk 0.6.2's parser is the independent oracle for byte layouts, enums and bit meanings.

    Its results are recorded in a fixture (see ``_piper_sdk_oracle``), so this runs without the SDK.
    """
    recorded = oracle.recording()
    assert recorded["piper_sdk"] == "0.6.2" and len(recorded["cases"]) == 32
    # Every control mode (8) and arm status (16) the SDK names, and its UNKNOWN, occur in the recording.
    assert len({case["sdk"]["ctrl_mode"] for case in recorded["cases"]}) == 9
    assert len({case["sdk"]["arm_status"] for case in recorded["cases"]}) == 17
    for case in recorded["cases"]:
        _assert_decoded_as_the_sdk(oracle.recorded_frames(case), case["sdk"])


def test_the_recording_is_what_the_installed_piper_sdk_decodes():
    pytest.importorskip("piper_sdk")
    pytest.importorskip("can")

    for case in oracle.recording()["cases"]:
        assert oracle.sdk_decode(oracle.recorded_frames(case)) == case["sdk"]


def test_decoding_agrees_with_the_installed_piper_sdk_parser():
    """Random frames straight through the installed SDK, where there is one."""
    pytest.importorskip("piper_sdk")
    can = pytest.importorskip("can")
    from piper_sdk.piper_msgs.msg_v2 import PiperMessage
    from piper_sdk.protocol.protocol_v2.piper_protocol_v2 import C_PiperParserV2

    rng = random.Random(20261216)
    for _ in range(2000):
        frames = {can_id: rng.randbytes(8) for can_id in oracle.FRAME_IDS}
        _assert_decoded_as_the_sdk(frames, oracle.sdk_decode(frames))
    # The SDK's parser knows only the default ids: an offset group is invisible to it.
    parser = C_PiperParserV2()
    for status_id in (0x2B1, 0x2C1):
        frame = can.Message(arbitration_id=status_id, data=bytes(8), is_extended_id=False)
        assert not parser.DecodeMessage(frame, PiperMessage())


def test_importing_the_decoder_loads_neither_the_adapter_nor_the_agent_stack(tmp_path):
    """``scan`` needs only the decoder; the package's public names still resolve on first access."""
    script = """
        import sys
        from jiuwensymbiosis.adapters.piper import can_probe

        heavy = sorted(m for m in sys.modules if m.startswith(("openjiuwen", "jiuwensymbiosis.agent")))
        adapter = sorted(m for m in sys.modules if m.startswith("jiuwensymbiosis.adapters.piper."))
        assert not heavy and adapter == ["jiuwensymbiosis.adapters.piper.can_probe"], (heavy, adapter)

        import jiuwensymbiosis.adapters.piper as piper

        # Before any public name is touched: dir() lists them (builder discovery scans it) and the
        # submodules the package used to import eagerly are still its attributes.
        listed = dir(piper)
        assert {"build_piper_session", "PiperEnv", "session", "geometry"} <= set(listed), listed
        assert piper.session.__name__ == "jiuwensymbiosis.adapters.piper.session"
        assert piper.geometry.__name__ == "jiuwensymbiosis.adapters.piper.geometry"
        from jiuwensymbiosis.adapters.piper import (
            PiperApi, PiperConfig, PiperEnv, build_piper_session, load_calibration_artifact,
        )
        from jiuwensymbiosis.adapters.piper import _calibration, api, config, env, session

        assert (PiperApi, PiperConfig, PiperEnv) == (api.PiperApi, config.PiperConfig, env.PiperEnv)
        assert build_piper_session is session.build_piper_session
        assert load_calibration_artifact is _calibration.load_calibration
        assert piper.__all__ == [
            "PiperConfig", "PiperEnv", "PiperApi", "build_piper_session", "load_calibration_artifact",
        ]
        assert getattr(piper, "not_a_public_name", None) is None
        try:
            piper.not_a_public_name
        except AttributeError:
            print("unknown names raise AttributeError")
        """
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH"))))}
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "unknown names raise AttributeError"


class _BrokenOnImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Makes one module raise ``AttributeError`` while it is imported, as a broken dependency would."""

    def __init__(self, fullname: str, error: AttributeError) -> None:
        self.fullname = fullname
        self.error = error

    def find_spec(self, fullname, path, target=None):
        return importlib.util.spec_from_loader(fullname, self) if fullname == self.fullname else None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise self.error


@pytest.mark.parametrize(("name", "module"), [("build_piper_session", "session"), ("geometry", "geometry")])
def test_an_attribute_error_while_importing_a_lazy_name_surfaces_as_import_error(monkeypatch, name, module):
    """A getattr default or hasattr must not turn a broken import into "the adapter has no such name"."""
    fullname = f"jiuwensymbiosis.adapters.piper.{module}"
    broken = AttributeError("module 'numpy' has no attribute 'float'")
    # On the namespace itself: hasattr() inside monkeypatch.delattr would run the lazy import.
    monkeypatch.delitem(vars(piper), module, raising=False)
    monkeypatch.delitem(vars(piper), name, raising=False)
    monkeypatch.delitem(sys.modules, fullname, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BrokenOnImport(fullname, broken), *sys.meta_path])

    with pytest.raises(ImportError) as raised:
        getattr(piper, name, None)

    assert raised.value.__cause__ is broken and name in str(raised.value)
    with pytest.raises(ImportError):
        hasattr(piper, name)
