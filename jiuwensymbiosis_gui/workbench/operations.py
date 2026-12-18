# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""The Runtime operations the workbench takes leases under, and where the operator finds each holder.

A lease record names its operation (``MaintenanceOwner.acquire``, Runtime jobs). The engines and the host
acquire under these names and ``AppState`` names a holder by them, so a new or renamed operation changes here
once. The Runtime job's own name comes from the core.
"""

from __future__ import annotations

from jiuwensymbiosis.runtime import TASK_OPERATION

__all__ = [
    "CALIBRATION_CAPTURE",
    "CALIBRATION_DRY_RUN",
    "CALIBRATION_TEACHING",
    "CHAT_SESSION",
    "HARDWARE_GUIDING",
    "LABELS",
    "PERCEPTION_PREVIEW",
    "RETURN_TO_START",
]

CHAT_SESSION = "chat_session"
PERCEPTION_PREVIEW = "perception_preview"
HARDWARE_GUIDING = "hardware_guiding"
CALIBRATION_TEACHING = "calibration_teaching"
CALIBRATION_CAPTURE = "calibration_capture"
CALIBRATION_DRY_RUN = "calibration_dry_run"
RETURN_TO_START = "return_to_start"

# Where the operator finds the holder of each operation this workbench starts.
LABELS = {
    TASK_OPERATION: "「运行」页的任务",
    RETURN_TO_START: "「运行」页的回到起始位",
    CHAT_SESSION: "「对话」页的对话",
    PERCEPTION_PREVIEW: "「工具」页的感知测试",
    HARDWARE_GUIDING: "「工具」页的硬件控制",
    CALIBRATION_TEACHING: "「工具」页的手眼标定",
    CALIBRATION_CAPTURE: "「工具」页的手眼标定",
    CALIBRATION_DRY_RUN: "「工具」页的手眼标定",
}
