# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""piper_sdk's own parser as the oracle for the Piper CAN decoder, recorded so the check needs no SDK.

``piper_sdk_0_6_2_decoded.json`` holds frame sets and what piper_sdk 0.6.2 (``C_PiperParserV2``)
decoded from them. It was written by this module, run from the repository root in an environment
with piper_sdk 0.6.2 and python-can installed:

    python -m tests.unit_tests.adapters.piper._piper_sdk_oracle

``test_can_probe`` checks the decoder against the recording without the SDK, and checks the
recording against the SDK wherever piper_sdk is installed.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

FIXTURE = Path(__file__).with_name("piper_sdk_0_6_2_decoded.json")
SDK_VERSION = "0.6.2"
# Status, joints and the six joint drivers: the frames the decoder reads.
FRAME_IDS = (0x2A1, 0x2A5, 0x2A6, 0x2A7, *range(0x261, 0x267))
# piper_sdk ArmLowSpdFeedback.foc_status fields that flag a driver fault, in bit order.
SDK_FAULTS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "collision_status",
    "driver_error_status",
    "stall_status",
)


def frame_sets(randoms: int = 14) -> list[dict[int, bytes]]:
    """Every control mode and arm status byte the SDK names, some it does not, then random frame sets."""
    rng = random.Random(20261216)
    ctrl_bytes = [*range(0x00, 0x09), 0xFF]
    status_bytes = [*range(0x00, 0x11), 0xFF]
    sets = []
    for index, status in enumerate(status_bytes):
        frames = {can_id: rng.randbytes(8) for can_id in FRAME_IDS}
        frames[0x2A1] = bytes([ctrl_bytes[index % len(ctrl_bytes)], status]) + frames[0x2A1][2:]
        sets.append(frames)
    sets += [{can_id: rng.randbytes(8) for can_id in FRAME_IDS} for _ in range(randoms)]
    return sets


def sdk_decode(frames: dict[int, bytes]) -> dict[str, Any]:
    """What piper_sdk's parser makes of ``frames``, in its own names and raw units."""
    import can
    from piper_sdk.piper_msgs.msg_v2 import PiperMessage
    from piper_sdk.protocol.protocol_v2.piper_protocol_v2 import C_PiperParserV2

    parser = C_PiperParserV2()
    message = PiperMessage()
    for can_id, data in frames.items():
        if not parser.DecodeMessage(can.Message(arbitration_id=can_id, data=data, is_extended_id=False), message):
            raise ValueError(f"piper_sdk does not decode 0x{can_id:03X}")
    status = message.arm_status_msgs
    errors = status.err_status
    joints = message.arm_joint_feedback
    drivers = [getattr(message, f"arm_low_spd_feedback_{joint}") for joint in range(1, 7)]
    return {
        "ctrl_mode": status.ctrl_mode.name,
        "arm_status": status.arm_status.name,
        "comm_lost": [j for j in range(1, 7) if getattr(errors, f"communication_status_joint_{j}")],
        "at_limit": [j for j in range(1, 7) if getattr(errors, f"joint_{j}_angle_limit")],
        "joints_mdeg": [getattr(joints, f"joint_{j}") for j in range(1, 7)],
        "enabled": [bool(driver.foc_status.driver_enable_status) for driver in drivers],
        "voltage_dv": [driver.vol for driver in drivers],
        "faults": [[name for name in SDK_FAULTS if getattr(driver.foc_status, name)] for driver in drivers],
    }


def recording() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def recorded_frames(case: dict[str, Any]) -> dict[int, bytes]:
    return {int(can_id, 16): bytes.fromhex(data) for can_id, data in case["frames"].items()}


def main() -> None:
    from importlib.metadata import version

    installed = version("piper_sdk")
    if installed != SDK_VERSION:
        parser = argparse.ArgumentParser(description="Regenerate the Piper CAN decoder test fixture.")
        parser.error(f"piper_sdk {installed} is installed; the recording is of {SDK_VERSION}")
    cases = [
        {"frames": {f"{can_id:03X}": data.hex() for can_id, data in frames.items()}, "sdk": sdk_decode(frames)}
        for frames in frame_sets()
    ]
    # One case per line keeps the file small and its diffs readable.
    lines = ",\n".join(json.dumps(case, sort_keys=True, separators=(",", ":")) for case in cases)
    FIXTURE.write_text(f'{{"piper_sdk": "{SDK_VERSION}", "cases": [\n{lines}\n]}}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
