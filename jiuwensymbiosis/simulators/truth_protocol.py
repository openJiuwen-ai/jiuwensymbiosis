# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Wire constants shared by simulation.truth providers and task evidence readers.

The standalone worker loads the simulator package under a private name and
cannot import the host package. Keep this module standard-library only.
"""

from typing import Literal

TRUTH_SOURCE: Literal["simulation_ground_truth"] = "simulation_ground_truth"
TRUTH_WORLD_FRAME = "world"
TRUTH_LENGTH_UNIT = "m"
TRUTH_UNKNOWN_ENTITY = "unknown_entity_id"
TRUTH_EXPIRED_SNAPSHOT = "snapshot_expired_or_scene_reset"
