# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""What a Piper says on its CAN bus, heard without sending a frame: the decoder ``jiuwensymbiosis-can scan`` uses.

A powered Piper broadcasts its state whether or not it is enabled or controlled: status, end
pose, joints and gripper (0x2A1–0x2A8), per-motor speed/current (0x251–0x256) and per-driver
voltage, temperature and status (0x261–0x266). :func:`report` decodes one receive-only
``BusSample`` of that traffic and :func:`describe` renders the result; the body-agnostic link
listing around them lives in ``adapters/_common/socketcan.py``. This module imports nothing else
of the adapter, so a scan does not load the agent stack.

Nothing in that traffic identifies the arm itself (piper_sdk can query only a firmware
version). The stable identity is the USB-CAN adapter's serial, which the scan shows per link.

Byte layouts follow piper_sdk ``protocol_v2`` (``piper_protocol_v2.py``) and its message
classes ``arm_feedback_status.py`` / ``arm_feedback_low_spd.py``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from jiuwensymbiosis.adapters._common.socketcan import BusSample

__all__ = ["MIN_LISTEN_S", "PiperBusReport", "describe", "report"]

_STATUS_ID = 0x2A1
_JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)  # each: two big-endian int32 joints, 0.001 deg
_DRIVER_IDS = tuple(range(0x261, 0x267))  # one per joint: low-speed driver info
# piper_sdk MasterSlaveConfig(feedback_offset=0x10 / 0x20) moves the whole 0x2A1–0x2A8 feedback group
# to 0x2B1–0x2B8 / 0x2C1–0x2C8 (piper_sdk msg_v2/can_id.py, transmit/arm_master_slave_config.py), so
# that two arms can share a bus. The SDK documents no offset for the driver frames 0x261–0x266.
_FEEDBACK_OFFSETS = (0x00, 0x10, 0x20)
_PAYLOAD = 8  # a Piper sends every feedback frame with 8 data bytes

# The arm's main controller sends its feedback at a fixed 200 Hz: "The PiPER's 200 Hz feedback rate
# is an inherent limitation of the arm's main controller and cannot be changed" (AgileX maintainer
# in agilexrobotics/piper_sdk issue #130, 2026-10-27, asked about the joint 0x2A5-0x2A7 and motor
# 0x251-0x256 frames). A bench capture (2026-11-19) measured 200 Hz on every 0x2A1-0x2A8 and
# 0x251-0x256 id, the status frame included, and 40 Hz on the driver-state frames 0x261-0x266.
# Two arms on the same ids send the status frame at 400 Hz. Frames lost before they are read only
# lower a count, so the threshold sits just above what one arm can reach at the shortest listen
# (200 Hz plus one frame in 0.05 s = 220 Hz): two arms read above it unless 40 % of their status
# frames were lost, and losses in this host's receive queue are reported as drops and stop the
# decoding (see :func:`report`).
_ONE_ARM_HZ = 200.0
_MORE_THAN_ONE_HZ = 1.2 * _ONE_ARM_HZ
# A frame count over T seconds is uncertain by one frame, i.e. by 1/T Hz: 20 Hz at 0.05 s, which keeps
# one arm below the threshold. The status frame comes about ten times in that window, each driver-state
# frame about twice.
MIN_LISTEN_S = 0.05

# piper_sdk ArmMsgFeedbackStatusEnum names, so logs and the SDK read the same.
_CTRL_MODES = {
    0x00: "STANDBY",
    0x01: "CAN_CTRL",
    0x02: "TEACHING_MODE",
    0x03: "ETHERNET_CONTROL_MODE",
    0x04: "WIFI_CONTROL_MODE",
    0x05: "REMOTE_CONTROL_MODE",
    0x06: "LINKAGE_TEACHING_INPUT_MODE",
    0x07: "OFFLINE_TRAJECTORY_MODE",
}
_ARM_STATUS = {
    0x00: "NORMAL",
    0x01: "EMERGENCY_STOP",
    0x02: "NO_SOLUTION",
    0x03: "SINGULARITY_POINT",
    0x04: "TARGET_POS_EXCEEDS_LIMIT",
    0x05: "JOINT_COMMUNICATION_ERR",
    0x06: "JOINT_BRAKE_NOT_RELEASED",
    0x07: "COLLISION_OCCURRED",
    0x08: "OVERSPEED_DURING_TEACHING_DRAG",
    0x09: "JOINT_STATUS_ERR",
    0x0A: "OTHER_ERR",
    0x0B: "TEACHING_RECORD",
    0x0C: "TEACHING_EXECUTION",
    0x0D: "TEACHING_PAUSE",
    0x0E: "MAIN_CONTROLLER_NTC_OVER_TEMPERATURE",
    0x0F: "RELEASE_RESISTOR_NTC_OVER_TEMPERATURE",
}
# Driver status byte (0x261–0x266 byte 5): bit → fault name. Bit 6 is "enabled", not a fault.
_DRIVER_FAULTS = (
    (0, "voltage_too_low"),
    (1, "motor_overheating"),
    (2, "driver_overcurrent"),
    (3, "driver_overheating"),
    (4, "collision_protection"),
    (5, "driver_error"),
    (7, "stall"),
)
_DRIVER_ENABLED_BIT = 6


@dataclass(frozen=True)
class PiperBusReport:
    """One link's Piper traffic, decoded. ``present`` False means no Piper feedback was heard there.

    Fault fields hold every flag seen set at any moment of the listen; modes, joints, enable state
    and voltage are the latest values.
    """

    interface: str
    frames: int
    listen_s: float
    present: bool
    # Feedback-id offset of each Piper feedback group heard: 0x00 (0x2A1..), 0x10 (0x2B1..), 0x20 (0x2C1..).
    feedback_offsets: tuple[int, ...] = ()
    # Status frames per second on the busiest status id heard; one arm sends 200.
    status_hz: float | None = None
    # Receive-queue drops reported by the kernel, or None if the counter is unavailable.
    # Reported drops prevent state decoding because they can hide a second sender.
    frames_dropped: int | None = 0
    # Why the traffic comes from more than one sender. When set, nothing below is decoded: the latest
    # frames of two arms would read as one arm that does not exist.
    more_than_one_sender: str | None = None
    ctrl_mode: str | None = None
    arm_status: str | None = None
    # Joints (1-based) the controller flags: lost driver communication / past an angle limit.
    joints_comm_lost: tuple[int, ...] = ()
    joints_at_limit: tuple[int, ...] = ()
    joints_deg: tuple[float, ...] | None = None
    # Per joint, from the driver status; None for a joint whose driver frame was not heard.
    motors_enabled: tuple[bool | None, ...] | None = None
    # The lowest driver supply voltage: a low reading is the one that matters.
    voltage_v: float | None = None
    # "J<n> <fault>" for every driver fault bit seen set.
    driver_faults: tuple[str, ...] = ()
    # Joints whose driver frame was not heard: their faults and enable state are unknown, not absent.
    drivers_unheard: tuple[int, ...] = ()
    # True: every driver reports enabled; False: some driver reports disabled; None: none reports
    # disabled but some were not heard. A field rather than a property, so JSON output carries it.
    enabled: bool | None = field(init=False)

    def __post_init__(self) -> None:
        states = self.motors_enabled or ()
        enabled: bool | None = None
        if False in states:
            enabled = False
        elif states and None not in states:
            enabled = True
        object.__setattr__(self, "enabled", enabled)


def _group_ids(offset: int) -> tuple[int, ...]:
    return tuple(can_id + offset for can_id in (_STATUS_ID, *_JOINT_IDS))


def _group_heard(sample: BusSample, offset: int) -> bool:
    return all(_PAYLOAD in sample.lengths.get(can_id, ()) for can_id in _group_ids(offset))


def _more_than_one_sender(sample: BusSample, groups: list[int], status_hz: float | None) -> str | None:
    if len(groups) > 1:
        heads = ", ".join(f"0x{_STATUS_ID + offset:03X}" for offset in groups)
        return f"one arm per feedback group, groups at {heads}"
    piper_ids = (*_group_ids(groups[0]), *_DRIVER_IDS)
    if any(sample.lengths.get(can_id, {_PAYLOAD}) != {_PAYLOAD} for can_id in piper_ids):
        return f"frames of another length on the Piper status, joint or driver ids (a Piper sends {_PAYLOAD} bytes)"
    if status_hz is not None and status_hz > _MORE_THAN_ONE_HZ:
        return f"status frames at {status_hz:.0f} Hz; one arm sends {_ONE_ARM_HZ:.0f} Hz"
    return None


@dataclass(frozen=True)
class _Drivers:
    enabled: tuple[bool | None, ...]
    voltages: tuple[float, ...]
    faults: tuple[str, ...]
    unheard: tuple[int, ...]


def _drivers(sample: BusSample) -> _Drivers:
    """The six joint drivers' status frames: latest enable bit and voltage, every fault bit seen.

    Called once :func:`_more_than_one_sender` found no frame of another length, so a driver id was
    either heard with 8-byte frames only or not at all.
    """
    enabled: list[bool | None] = []
    voltages: list[float] = []
    faults: list[str] = []
    unheard: list[int] = []
    for joint, can_id in enumerate(_DRIVER_IDS, 1):
        if can_id not in sample.last:
            enabled.append(None)
            unheard.append(joint)
            continue
        data = sample.last[can_id]
        voltages.append(int.from_bytes(data[0:2], "big") / 10.0)
        enabled.append(bool(data[5] & (1 << _DRIVER_ENABLED_BIT)))
        seen = sample.ored[can_id][5]
        faults += [f"J{joint} {name}" for bit, name in _DRIVER_FAULTS if seen & (1 << bit)]
    return _Drivers(tuple(enabled), tuple(voltages), tuple(faults), tuple(unheard))


def report(sample: BusSample) -> PiperBusReport:
    """Decode what a Piper on ``sample.interface`` reported during the sample."""
    groups = [offset for offset in _FEEDBACK_OFFSETS if _group_heard(sample, offset)]
    if not groups:
        return PiperBusReport(
            interface=sample.interface,
            frames=sample.total,
            listen_s=sample.duration_s,
            present=False,
            frames_dropped=sample.dropped,
        )
    rates = [sample.rate_hz(_STATUS_ID + offset) for offset in groups]
    status_hz = max((rate for rate in rates if rate is not None), default=None)
    reason = _more_than_one_sender(sample, groups, status_hz)
    if reason is not None or sample.dropped:
        return PiperBusReport(
            interface=sample.interface,
            frames=sample.total,
            listen_s=sample.duration_s,
            present=True,
            feedback_offsets=tuple(groups),
            status_hz=status_hz,
            frames_dropped=sample.dropped,
            more_than_one_sender=reason,
        )
    offset = groups[0]
    status = sample.last[_STATUS_ID + offset]
    err_code = int.from_bytes(sample.ored[_STATUS_ID + offset][6:8], "big")
    joints: list[float] = []
    for can_id in _JOINT_IDS:
        joints += [value / 1000.0 for value in struct.unpack(">ii", sample.last[can_id + offset])]
    drivers = _drivers(sample)
    return PiperBusReport(
        interface=sample.interface,
        frames=sample.total,
        listen_s=sample.duration_s,
        present=True,
        feedback_offsets=(offset,),
        status_hz=status_hz,
        frames_dropped=sample.dropped,
        ctrl_mode=_CTRL_MODES.get(status[0], f"UNKNOWN_0x{status[0]:02X}"),
        arm_status=_ARM_STATUS.get(status[1], f"UNKNOWN_0x{status[1]:02X}"),
        joints_comm_lost=tuple(j + 1 for j in range(6) if err_code & (1 << j)),
        joints_at_limit=tuple(j + 1 for j in range(6) if err_code & (1 << (8 + j))),
        joints_deg=tuple(joints),
        motors_enabled=drivers.enabled,
        voltage_v=min(drivers.voltages) if drivers.voltages else None,
        driver_faults=drivers.faults,
        drivers_unheard=drivers.unheard,
    )


def _enable_text(arm: PiperBusReport) -> str:
    if arm.enabled is None:
        return "enable unknown"
    if arm.enabled:
        return "enabled"
    states = arm.motors_enabled or ()
    if all(state is False for state in states):
        return "disabled"
    # Name the joints heard disabled: the others are enabled or, when not heard, listed as such below.
    return ", ".join(f"J{joint}" for joint, state in enumerate(states, 1) if state is False) + " disabled"


def describe(arm: PiperBusReport) -> str:
    """One line on what :func:`report` found, for the scan listing."""
    dropped = f", {arm.frames_dropped} dropped by this host" if arm.frames_dropped else ""
    if arm.frames_dropped is None:
        dropped = ", receive-queue drop count unavailable"
    if not arm.present:
        return f"no Piper heard in {arm.listen_s:.2f} s ({arm.frames} frames{dropped})"
    if arm.more_than_one_sender is not None:
        return f"more than one Piper sender ({arm.more_than_one_sender}); state not decoded"
    if arm.frames_dropped:
        return (
            f"Piper heard, but this host dropped {arm.frames_dropped} frames, so one sender cannot be told "
            "from two; state not decoded (listen again)"
        )
    head = "Piper"
    offset = arm.feedback_offsets[0] if arm.feedback_offsets else 0x00
    if offset:
        head += (
            f" with feedback ids offset by 0x{offset:02X} (0x{_STATUS_ID + offset:03X}..; "
            "piper_sdk's default parser does not read them)"
        )
    joints = ", ".join(f"{value:.1f}" for value in arm.joints_deg or ())
    voltage = f"{arm.voltage_v:.1f}V" if arm.voltage_v is not None else "?V"
    problems = [*arm.driver_faults]
    problems += [f"J{joint} comm lost" for joint in arm.joints_comm_lost]
    problems += [f"J{joint} at limit" for joint in arm.joints_at_limit]
    problems += [f"J{joint} driver not heard" for joint in arm.drivers_unheard]
    text = f"{head} {arm.ctrl_mode}/{arm.arm_status}, {_enable_text(arm)}, {voltage}, joints [{joints}]"
    if arm.frames_dropped is None:
        problems.append("receive-queue drop count unavailable")
    return text + (f"; {'; '.join(problems)}" if problems else "")
