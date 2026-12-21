# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from jiuwensymbiosis.kinematics import ik_pinocchio
from jiuwensymbiosis.kinematics.fk import fk_chain
from jiuwensymbiosis.kinematics.urdf_chain import parse_chain
from tests.mocks.arm_urdf import write_arm_urdf


@pytest.mark.skipif(not ik_pinocchio.pin_available(), reason="pinocchio is unavailable")
def test_parallel_solves_for_the_same_urdf_use_separate_data(tmp_path, monkeypatch):
    urdf = write_arm_urdf(tmp_path)
    chain = parse_chain(urdf, "base_link", "link6")
    joints = chain.movable_names()
    ik_pinocchio.warm(urdf)
    both_solved_fk = Barrier(2, timeout=5.0)
    forward = ik_pinocchio.pin.forwardKinematics
    models, workspaces = [], []

    def synchronized_fk(model, data, q):
        models.append(model)
        workspaces.append(data)
        forward(model, data, q)
        both_solved_fk.wait()

    monkeypatch.setattr(ik_pinocchio.pin, "forwardKinematics", synchronized_fk)

    def solve(base_angle):
        start = dict(zip(joints, [base_angle, 0.2, -0.8, 0.0, 0.1, 0.0], strict=True))
        target = fk_chain(chain, start)
        result = ik_pinocchio.solve_pose_ik_pin(
            urdf,
            joints,
            "link6",
            chain.limits(),
            target[:3, 3],
            approach_target=target[:3, 2],
            paddle_target=target[:3, 0],
            tool_approach_local=(0.0, 0.0, 1.0),
            tool_paddle_local=(1.0, 0.0, 0.0),
            tcp_offset_local=(0.0, 0.0, 0.0),
            q_fixed={},
            q_init=start,
            max_iters=1,
            n_restarts=0,
        )
        assert result.converged
        assert result.q == pytest.approx(start)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(solve, (0.3, -0.9)))

    assert len(models) == 2 and models[0] is models[1]
    assert workspaces[0] is not workspaces[1]
